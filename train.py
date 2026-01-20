#####################################################################################
# 
# 
# 
# 
# 
#####################################################################################

import os
import torch
import torchvision
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.refraction_utils import compute_refraction_quality_metrics, create_refraction_visualization
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        # 1. 获取 Mask
        gt_mask = viewpoint_cam.gt_alpha_mask
        
        if gt_mask is not None:
            # --- Constraint A: Alpha Loss ---
            rend_alpha = render_pkg["rend_alpha"]
            loss_mask = l1_loss(rend_alpha, gt_mask)
            
            lambda_mask = 0.5 
            loss += lambda_mask * loss_mask

            # --- Constraint B: 强力穿透约束 (掏空内部) ---
            # 只要数据集提供了背景深度真值 (bg_depth)，就强迫渲染出的背景深度等于真值。
            # 只有当猴头内部是空心时，光线才能穿透并打到远处的背景上。
            # 如果内部有实心点，pred_bg_depth 会变小，产生巨大 Loss，从而逼迫内部点消失。
            
            if "render_bg_depth" in render_pkg and hasattr(viewpoint_cam, "bg_depth") and viewpoint_cam.bg_depth is not None:
                pred_bg_depth = render_pkg["render_bg_depth"]
                gt_bg_depth = viewpoint_cam.bg_depth
                
                # 强迫预测深度 = 背景墙的真值深度
                bg_depth_loss = l1_loss(pred_bg_depth, gt_bg_depth)
                
                # 给予极高的权重 (10.0)，强迫执行掏空
                # loss += 10.0 * bg_depth_loss

            # (兜底逻辑：如果没有真值，才用原来的弱约束)
            elif "render_bg_depth" in render_pkg:
                bg_depth = render_pkg["render_bg_depth"]
                bg_region = (1.0 - gt_mask)
                bg_dist_loss = torch.mean(torch.relu(4.9 - bg_depth) * bg_region)
                loss += 2.0 * bg_dist_loss

        if viewpoint_cam.glass_depth is not None and viewpoint_cam.glass_normal is not None:
            render_depth = render_pkg["surf_depth"]
            render_normal = render_pkg["rend_normal"]
            gt_depth = viewpoint_cam.glass_depth
            gt_normal = viewpoint_cam.glass_normal
            mask = viewpoint_cam.gt_alpha_mask.to(render_depth.device)
            
            masked_render_depth = render_depth * mask
            masked_gt_depth = gt_depth * mask
            depth_loss = l1_loss(masked_render_depth, masked_gt_depth)
            
            masked_render_normal = render_normal * mask
            masked_gt_normal = gt_normal * mask
            normal_loss = l1_loss(masked_render_normal, masked_gt_normal)
            
            # total_loss = loss + opt.lambda_depth * depth_loss + opt.lambda_normal * normal_loss
            total_loss = loss + 1.0 * depth_loss # + 0.0 * normal_loss
        else:
            total_loss = loss 
            depth_loss = torch.tensor(0.0, device="cuda")
            normal_loss = torch.tensor(0.0, device="cuda")
        
        if iteration % 500 == 0 and tb_writer is not None:
            try:
                if all(key in render_pkg for key in ['refracted_bg', 'render_bg_rgb', 'rend_alpha']):
                    metrics = compute_refraction_quality_metrics(
                        render_pkg['refracted_bg'],
                        render_pkg['render_bg_rgb'],
                        render_pkg['rend_alpha']
                    )
                    for name, value in metrics.items():
                        tb_writer.add_scalar(f'refraction_metrics/{name}', value, iteration)
                    if iteration % 2000 == 0 and viewpoint_cam.glass_depth is not None:
                        viz = create_refraction_visualization(
                            render_pkg['refracted_bg'],
                            render_pkg['render_bg_rgb'],
                            render_pkg['rend_alpha'],
                            render_pkg['rend_normal']
                        )
                        viz_dir = os.path.join(dataset.model_path, "training_refraction_viz")
                        os.makedirs(viz_dir, exist_ok=True)
                        torchvision.utils.save_image(
                            viz,
                            os.path.join(viz_dir, f"refraction_viz_iter_{iteration:06d}.png")
                        )
            except Exception as e:
                print(f"Refraction metrics computation failed: {e}")

        total_loss.backward()
        
        # [修改点 1] 原来的硬投影代码被移除，移到了 optimizer.step() 之后
        # 这样可以防止优化器根据梯度再次把点推离球面

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if viewpoint_cam.glass_depth is not None and viewpoint_cam.glass_normal is not None:
                ema_dist_for_log = 0.4 * depth_loss.item() + 0.6 * ema_dist_for_log
                ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
            else:
                ema_dist_for_log = 0.0
                ema_normal_for_log = 0.0

            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "distort": f"{ema_dist_for_log:.{5}f}",
                    "normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)

                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if tb_writer is not None:
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)

            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                is_glass, is_bg = gaussians.separate_gaussians(radius=gaussians.glass_radius)
                all_visibility_filter = torch.zeros(len(gaussians.max_radii2D), dtype=torch.bool, device="cuda")

                if is_glass.sum() > 0:
                    all_visibility_filter[is_glass] = visibility_filter
                    visible_glass_mask = all_visibility_filter & is_glass
                    if visible_glass_mask.sum() > 0:
                        gaussians.max_radii2D[visible_glass_mask] = torch.max(
                            gaussians.max_radii2D[visible_glass_mask], 
                            radii[visibility_filter]
                        )
                    gaussians.add_densification_stats(viewspace_point_tensor, all_visibility_filter)
                else:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold)
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.05, scene.cameras_extent, size_threshold, iteration, scene)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

# ================= [完整修改: 深杀浅吸策略] =================
            # 每 500 次迭代执行一次大清洗
            if iteration % 500 == 0 and viewpoint_cam.glass_depth is not None:
                with torch.no_grad():
                    # 1. 准备投影数据
                    gt_depth = viewpoint_cam.glass_depth
                    xyz_world = gaussians.get_xyz
                    R = viewpoint_cam.world_view_transform[:3, :3].transpose(0, 1)
                    T = viewpoint_cam.world_view_transform[3, :3]
                    xyz_cam = xyz_world @ R + T
                    
                    # 2. 投影到屏幕
                    focal_x = viewpoint_cam.image_width / (2 * np.tan(viewpoint_cam.FoVx / 2))
                    focal_y = viewpoint_cam.image_height / (2 * np.tan(viewpoint_cam.FoVy / 2))
                    
                    u = (xyz_cam[:, 0] * focal_x / xyz_cam[:, 2]) + viewpoint_cam.image_width / 2.0
                    v = (xyz_cam[:, 1] * focal_y / xyz_cam[:, 2]) + viewpoint_cam.image_height / 2.0
                    
                    h, w = viewpoint_cam.image_height, viewpoint_cam.image_width
                    valid_mask = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (xyz_cam[:, 2] > 0.1)
                    
                    if valid_mask.sum() > 0:
                        # 3. 获取真值与当前深度
                        u_long = u[valid_mask].long().clamp(0, w-1)
                        v_long = v[valid_mask].long().clamp(0, h-1)
                        target_depth = gt_depth[0, v_long, u_long]
                        current_depth = xyz_cam[valid_mask, 2]
                        
                        # diff > 0 代表点在表面内部 (Inside)
                        diff = current_depth - target_depth
                        
                        # ================= [修正：双向吸附] =================
                        
                        # 使用绝对值 (abs) 来判定距离
                        abs_diff = diff.abs()

                        # 1. 保护区 (0 ~ 5mm)
                        # 无论是里面还是外面，只要贴得紧，就不动
                        # (这一步隐式包含在下面的逻辑里：只选 > 0.005 的)

                        # 2. 吸附区 (5mm ~ 5cm)
                        # 无论是在里面(diff>0) 还是在外面(diff<0)，只要在这个距离内，都吸！
                        # [改动点]: diff > 0.005  --->  abs_diff > 0.005
                        snap_mask_local = (abs_diff > 0.05) & (abs_diff < 0.2)
                        
                        # 3. 处决区 (> 5cm)
                        # 无论太深还是太飘，太远的垃圾直接杀
                        # [改动点]: diff >= 0.05  --->  abs_diff >= 0.05
                        kill_mask_local = (abs_diff >= 0.2) & (abs_diff < 1.0)
                        
                        
                        # --- 执行 A: 双向吸附 ---
                        if snap_mask_local.sum() > 0:
                            # 核心公式：Correction Ratio
                            # Target = Current * Ratio  ==>  Ratio = Target / Current
                            # 这个公式本身是数学通用的，无论 Current 比 Target 大还是小，
                            # 它都能算出正确的缩放比例，把点拉回 Target 位置。
                            correction_ratio = target_depth[snap_mask_local] / current_depth[snap_mask_local]
                            
                            valid_indices = torch.nonzero(valid_mask).squeeze()
                            target_indices = valid_indices[snap_mask_local]

                            xyz_cam_subset = xyz_cam[target_indices] * correction_ratio.unsqueeze(-1)
                            
                            R_inv = R.transpose(0, 1) 
                            xyz_world_fixed = (xyz_cam_subset - T) @ R_inv
                            
                            gaussians._xyz[target_indices] = xyz_world_fixed

                        # --- 执行 B: 双向处决 ---
                        if kill_mask_local.sum() > 0:
                            valid_indices = torch.nonzero(valid_mask).squeeze()
                            if valid_indices.dim() == 0: valid_indices = valid_indices.unsqueeze(0)
                            
                            kill_indices_global = valid_indices[kill_mask_local]
                            
                            global_kill_mask = torch.zeros(gaussians.get_xyz.shape[0], dtype=torch.bool, device="cuda")
                            global_kill_mask[kill_indices_global] = True
                            
                            gaussians.prune_points(global_kill_mask)

                # [原有的背景硬投影逻辑保留在这里]
                with torch.no_grad():
                    xyz = gaussians.get_xyz
                    dist = torch.norm(xyz, dim=1, keepdim=True)
                    bg_mask = (dist > 4.0).squeeze()
                    if bg_mask.sum() > 0:
                        target_radius = 5.0
                        bg_xyz = gaussians._xyz[bg_mask]
                        gaussians._xyz[bg_mask] = (bg_xyz / torch.norm(bg_xyz, dim=1, keepdim=True)) * target_radius

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

        with torch.no_grad():        
            if network_gui.conn == None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, keep_alive, scaling_modifer, render_mode = network_gui.receive()
                    if custom_cam != None:
                        render_pkg = render(custom_cam, gaussians, pipe, background, scaling_modifer)   
                        net_image = render_net_image(render_pkg, dataset.render_items, render_mode, custom_cam)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log
                    }
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    network_gui.conn = None

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0).to("cuda")
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[10_000, 80_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10_000, 80_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")