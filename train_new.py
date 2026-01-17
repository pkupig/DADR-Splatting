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
    ema_alpha_for_log = 0.0
    ema_bg_depth_for_log = 0.0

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

        # 利用 Mask (Alpha Constraint)
        if viewpoint_cam.gt_alpha_mask is not None:
            gt_mask = viewpoint_cam.gt_alpha_mask.cuda()
            
            #  Alpha Loss (严格约束)
            rend_alpha = render_pkg["rend_alpha"]
            alpha_loss = l1_loss(rend_alpha, gt_mask)
            loss += opt.lambda_alpha * alpha_loss
            
            # 统计用于日志
            ema_alpha_for_log = 0.4 * alpha_loss.item() + 0.6 * ema_alpha_for_log
            
            # 在背景区域强制零透明度
            # 对于Mask为0的背景区域，渲染的alpha必须接近0
            bg_mask = 1.0 - gt_mask  # 背景区域为1，前景为0
            bg_alpha_penalty = torch.mean(rend_alpha * bg_mask)  # 背景区域应尽可能透明
            loss += opt.lambda_alpha * 0.1 * bg_alpha_penalty  # 较小的权重
            
            # 在前景区强制高透明度
            fg_mask = gt_mask  # 前景区域为1，背景为0
            fg_alpha_target = 0.9  # 前景区透明度目标值（接近1但不完全是1，允许边缘柔和）
            fg_alpha_loss = l1_loss(rend_alpha * fg_mask, fg_alpha_target * fg_mask)
            loss += opt.lambda_alpha * 0.2 * fg_alpha_loss
        
        # 背景深度约束
        if viewpoint_cam.bg_depth is not None and "render_bg_depth" in render_pkg:
            gt_bg_depth = viewpoint_cam.bg_depth.cuda()
            render_bg_depth = render_pkg["render_bg_depth"]
            
            # 确保形状一致
            if gt_bg_depth.dim() == 3:
                gt_bg_depth = gt_bg_depth.squeeze(0)  # (1,H,W) -> (H,W)
            
            if render_bg_depth.dim() == 3:
                render_bg_depth = render_bg_depth.squeeze(0)
            
            # 只在前景区计算深度损失（背景区直接监督）
            if viewpoint_cam.gt_alpha_mask is not None:
                gt_mask = viewpoint_cam.gt_alpha_mask.cuda()
                
                # 背景区域的深度必须匹配gt_bg_depth
                bg_region = (1.0 - gt_mask.squeeze(0))  # 背景区域
                bg_region_mask = (bg_region > 0.5).float()
                
                if bg_region_mask.sum() > 0:
                    # 计算背景深度L1损失
                    bg_depth_loss = torch.sum(
                        torch.abs(render_bg_depth - gt_bg_depth) * bg_region_mask
                    ) / (bg_region_mask.sum() + 1e-8)
                    '''
                    # 背景深度必须大于某个阈值
                    bg_depth_min_threshold = 9.0  # 根据场景调整
                    bg_depth_penalty = torch.mean(
                        torch.relu(bg_depth_min_threshold - render_bg_depth) * bg_region_mask
                    )
                    '''
                    
                    total_bg_depth_loss = bg_depth_loss # + 0.1 * bg_depth_penalty
                    loss += opt.lambda_bg_depth * total_bg_depth_loss
                    
                    # 统计用于日志
                    ema_bg_depth_for_log = 0.4 * total_bg_depth_loss.item() + 0.6 * ema_bg_depth_for_log
                
                # 前景深度应小于背景深度
                fg_region = gt_mask.squeeze(0)  # 前景区域
                fg_region_mask = (fg_region > 0.5).float()
                
                if fg_region_mask.sum() > 0 and "surf_depth" in render_pkg:
                    render_fg_depth = render_pkg["surf_depth"].squeeze(0)
                    
                    # 在前景-背景边界区域检查深度关系
                    # 使用形态学操作获取边界区域
                    from scipy import ndimage
                    import numpy as np
                    
                    fg_np = fg_region_mask.cpu().numpy()
                    bg_np = bg_region_mask.cpu().numpy()
                    
                    # 计算边界区域（前景膨胀后与背景的交集）
                    fg_dilated = ndimage.binary_dilation(fg_np, iterations=3)
                    boundary_region = fg_dilated & bg_np
                    
                    if boundary_region.sum() > 0:
                        boundary_mask = torch.from_numpy(boundary_region).float().cuda()
                        
                        # 在边界区域，背景深度应该大于前景深度
                        depth_diff = render_fg_depth - render_bg_depth
                        boundary_depth_penalty = torch.mean(
                            torch.relu(depth_diff + 0.1) * boundary_mask  # 允许0.1的容差
                        )
                        
                        loss += opt.lambda_bg_depth * 0.05 * boundary_depth_penalty

        # 玻璃几何约束
        if viewpoint_cam.glass_depth is not None and viewpoint_cam.glass_normal is not None:
            render_depth = render_pkg["surf_depth"]
            render_normal = render_pkg["rend_normal"]
            gt_depth = viewpoint_cam.glass_depth
            gt_normal = viewpoint_cam.glass_normal
            
            if viewpoint_cam.gt_alpha_mask is not None:
                mask = viewpoint_cam.gt_alpha_mask.cuda()
            else:
                mask = torch.ones_like(render_depth)
            
            # Depth Loss (只在玻璃区域计算)
            masked_render_depth = render_depth * mask
            masked_gt_depth = gt_depth * mask
            depth_loss = l1_loss(masked_render_depth, masked_gt_depth)
            
            # Normal Loss (确保法线一致性)
            masked_render_normal = render_normal * mask
            masked_gt_normal = gt_normal * mask
            normal_loss = l1_loss(masked_render_normal, masked_gt_normal)
            
            # 组合 Total Loss
            total_loss = loss + \
                         opt.lambda_depth * depth_loss + \
                         opt.lambda_normal * normal_loss
            
            # 统计用于日志
            ema_dist_for_log = 0.4 * depth_loss.item() + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
        else:
            total_loss = loss 
            depth_loss = torch.tensor(0.0, device="cuda")
            normal_loss = torch.tensor(0.0, device="cuda")
            ema_dist_for_log = 0.0
            ema_normal_for_log = 0.0

        # 折射质量监控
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
                    
                    # 可视化保存
                    if iteration % 2000 == 0:
                        viz = create_refraction_visualization(
                            render_pkg['refracted_bg'],
                            render_pkg['render_bg_rgb'],
                            render_pkg['rend_alpha'],
                            render_pkg['rend_normal'] if 'rend_normal' in render_pkg else None,
                            render_pkg['surf_depth'] if 'surf_depth' in render_pkg else None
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

        iter_end.record()

        with torch.no_grad():
            # Progress bar 更新
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            
            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Depth": f"{ema_dist_for_log:.{5}f}",
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "Alpha": f"{ema_alpha_for_log:.{5}f}",
                    "BgDepth": f"{ema_bg_depth_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            
            if iteration == opt.iterations:
                progress_bar.close()

            # TensorBoard 日志
            if tb_writer is not None:
                tb_writer.add_scalar('train_loss_patches/total_loss', total_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/alpha_loss', ema_alpha_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/bg_depth_loss', ema_bg_depth_for_log, iteration)

            # 训练报告
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), 
                          testing_iterations, scene, render, (pipe, background))
            
            # 保存检查点
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # 密度化与剪枝
            if iteration < opt.densify_until_iter:
                # 分离玻璃和背景高斯
                is_glass, is_bg = gaussians.separate_gaussians(radius=gaussians.glass_radius)
                
                # 创建与所有高斯对应的可见性过滤器
                all_visibility_filter = torch.zeros(len(gaussians.max_radii2D), dtype=torch.bool, device="cuda")

                if is_glass.sum() > 0:
                    # 只设置玻璃高斯的可见性
                    all_visibility_filter[is_glass] = visibility_filter
                    
                    # 只更新可见的玻璃高斯的 max_radii2D
                    visible_glass_mask = all_visibility_filter & is_glass
                    if visible_glass_mask.sum() > 0:
                        gaussians.max_radii2D[visible_glass_mask] = torch.max(
                            gaussians.max_radii2D[visible_glass_mask], 
                            radii[visibility_filter]
                        )
                    
                    # 更新 densification stats（只针对玻璃高斯）
                    gaussians.add_densification_stats(viewspace_point_tensor, all_visibility_filter)
                else:
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter], 
                        radii[visibility_filter]
                    )
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                
                # 密度化和剪枝
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 
                        opt.opacity_cull, 
                        scene.cameras_extent, 
                        size_threshold
                    )
                
                # 重置透明度
                if iteration % opt.opacity_reset_interval == 0 or \
                   (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
            
            # 伪影清除
            if iteration > opt.densify_from_iter and iteration % 500 == 0:
                with torch.no_grad():
                    xyz = gaussians.get_xyz
                    opacity = gaussians.get_opacity
                    
                    # 分离玻璃和背景高斯
                    is_glass, is_bg = gaussians.separate_gaussians(radius=gaussians.glass_radius)
                    
                    # 清除低透明度且不在正确区域的高斯
                    # 对于玻璃高斯：应该在猴头区域
                    if is_glass.sum() > 0:
                        glass_xyz = xyz[is_glass]
                        glass_opacity = opacity[is_glass]
                        
                        # 猴头安全区域
                        in_monkey_box = (glass_xyz[:, 0].abs() < 1.37) & \
                                       (glass_xyz[:, 1].abs() < 0.86) & \
                                       (glass_xyz[:, 2].abs() < 1.0)
                        
                        # 低透明度且不在安全区域的玻璃高斯
                        low_opacity_glass = (glass_opacity.squeeze() < 0.1)
                        bad_glass_mask = low_opacity_glass & (~in_monkey_box)
                        
                        if bad_glass_mask.sum() > 0:
                            # 创建全量prune mask
                            full_prune_mask = torch.zeros(len(xyz), dtype=torch.bool, device="cuda")
                            full_prune_mask[is_glass] = bad_glass_mask
                            gaussians.prune_points(full_prune_mask)
                            print(f"[Iter {iteration}] Pruned {bad_glass_mask.sum()} bad glass Gaussians.")
                    
                    # 清除在背景区域但透明度太高的高斯（可能是鬼影）
                    if is_bg.sum() > 0:
                        bg_xyz = xyz[is_bg]
                        bg_opacity = opacity[is_bg]
                        
                        # 背景应该在圆柱区域外
                        dist_xy = torch.norm(bg_xyz[:, :2], dim=1)
                        in_background_zone = dist_xy > 1.8
                        
                        # 高透明度但在错误背景区域的高斯
                        high_opacity_bg = (bg_opacity.squeeze() > 0.5)
                        bad_bg_mask = high_opacity_bg & (~in_background_zone)
                        
                        if bad_bg_mask.sum() > 0:
                            full_prune_mask = torch.zeros(len(xyz), dtype=torch.bool, device="cuda")
                            full_prune_mask[is_bg] = bad_bg_mask
                            gaussians.prune_points(full_prune_mask)
                            print(f"[Iter {iteration}] Pruned {bad_bg_mask.sum()} bad background Gaussians.")

            # 优化器步骤
            if iteration < opt.iterations:
                # 梯度裁剪（防止极端梯度）
                torch.nn.utils.clip_grad_norm_(gaussians.get_xyz, max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(gaussians.get_opacity, max_norm=0.1)
                
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # 保存检查点
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save(
                    (gaussians.capture(), iteration), 
                    scene.model_path + "/chkpnt" + str(iteration) + ".pth"
                )

        # GUI交互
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
                        net_image_bytes = memoryview(
                            (torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
                        )
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log,
                        "alpha_loss": ema_alpha_for_log,
                        "bg_depth_loss": ema_bg_depth_for_log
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
                            bg_depth = render_pkg.get("render_bg_depth", torch.zeros_like(depth))
                            bg_depth_norm = bg_depth / (bg_depth.max() + 1e-8)
                            bg_depth_colormap = colormap(bg_depth_norm.cpu().numpy()[0], cmap='viridis')
                            
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/bg_depth".format(viewpoint.image_name), bg_depth_colormap[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except Exception as e:
                            print(f"Warning: Failed to log some visualization: {e}")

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
    training(lp.extract(args), op.extract(args), pp.extract(args), 
             args.test_iterations, args.save_iterations, 
             args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")
