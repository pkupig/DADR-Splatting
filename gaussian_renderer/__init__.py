#####################################################################################
# 
# 
# 
# 
# 
#####################################################################################

import torch
import math
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.point_utils import depth_to_normal
import torch.nn.functional as F
from utils.refraction_utils import validate_refraction_inputs, apply_refraction_composition

def depth_aware_refraction(bg_rgb, bg_depth, glass_depth, glass_normal, glass_alpha, ior_param, H, W):
    """
    执行深度感知折射扭曲
    输入张量形状: (C, H, W)
    """
    
    if bg_rgb.dim() == 3:
        bg_rgb = bg_rgb.unsqueeze(0)
        bg_depth = bg_depth.unsqueeze(0)
        glass_depth = glass_depth.unsqueeze(0)
        glass_normal = glass_normal.unsqueeze(0)
        glass_alpha = glass_alpha.unsqueeze(0)

    # 1. 计算虚拟距离 (Distance Delta)
    # delta_z: [1, 1, H, W]
    delta_z = torch.clamp(bg_depth - glass_depth, min=1e-4, max = 10) 

    # 2. 计算基于法线的偏移方向 (Normal-based Direction)
    # 法线需要归一化到 [-1, 1] 范围 (数据集是这个范围)
    # 法线通常是 (X, Y, Z)，我们使用 X, Y 分量进行屏幕空间偏移
    refract_dir = glass_normal[:, :2, :, :] # [1, 2, H, W]
    
    # 3. 计算最终偏移量 (Offset)
    if ior_param.numel() > 1:
        ior_strength = ior_param.mean()
    else:
        ior_strength = ior_param
    offset_world = refract_dir * delta_z * (ior_strength - 1.0)     
    # 4. 构建采样网格 (Grid Sample)
    y_grid, x_grid = torch.meshgrid(torch.linspace(-1, 1, H, device=bg_rgb.device),
                                    torch.linspace(-1, 1, W, device=bg_rgb.device),
                                    indexing='ij')
    base_grid = torch.stack((x_grid, y_grid), dim=2).unsqueeze(0) # [1, H, W, 2]
    
    # 5. 将世界偏移量转换为归一化屏幕空间坐标
    # 偏移量需要除以视图的尺寸 (W/2, H/2) 才能映射到 [-1, 1] 空间
    offset_norm = torch.cat([
        offset_world[:, 0:1] / (W/2),  # X 偏移量
        offset_world[:, 1:2] / (H/2)  # Y 偏移量
    ], dim=1).permute(0, 2, 3, 1) # [1, H, W, 2]

    # 6. apply Mask
    mask_permuted = glass_alpha.permute(0, 2, 3, 1) # [1, H, W, 1] (使用 Alpha 作为软 Mask)
    final_grid = base_grid + offset_norm * mask_permuted
    
    # 7. Grid Sample
    warped_bg = F.grid_sample(bg_rgb, final_grid, align_corners=True, padding_mode='border', mode='bilinear')
    
    # 返回扭曲后的背景
    return warped_bg.squeeze(0)

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug          #False
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        # currently don't support normal consistency loss if use precomputed covariance
        splat2world = pc.get_covariance(scaling_modifier)
        W, H = viewpoint_camera.image_width, viewpoint_camera.image_height
        near, far = viewpoint_camera.znear, viewpoint_camera.zfar
        ndc2pix = torch.tensor([
            [W / 2, 0, 0, (W-1) / 2],
            [0, H / 2, 0, (H-1) / 2],
            [0, 0, far-near, near],
            [0, 0, 0, 1]]).float().cuda().T
        world2pix =  viewpoint_camera.full_proj_transform @ ndc2pix
        cov3D_precomp = (splat2world[:, [0,1,3]] @ world2pix[:,[0,1,3]]).permute(0,2,1).reshape(-1, 9) # column major
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation
    
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    pipe.convert_SHs_python = False
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color
    
    print(f"Total gaussians: {len(means3D)}")
    print(f"Features shape: {shs.shape if shs is not None else 'None'}")
    
    is_glass, is_bg = pc.separate_gaussians(radius=pc.glass_radius)
    is_glass = is_glass.to(pc.get_ior.device)
    is_bg = is_bg.to(pc.get_xyz.device)
    if hasattr(pc, 'get_ior') and pc.get_ior.numel() > 0 and is_glass.sum() > 0:
        glass_ior = pc.get_ior[is_glass]
    else:
        print("WARNING: No IOR parameters found, using default IOR = 1.45")
        glass_ior = torch.tensor(1.45, device=pc.get_xyz.device)
    print(f"Glass gaussians: {is_glass.sum()}")
    print(f"Background gaussians: {is_bg.sum()}")    
    if is_bg.sum() == 0:
        print("WARNING: No background gaussians found!")
        bg_indices = torch.tensor([], dtype=torch.long, device=means3D.device)
    else:
        bg_indices = torch.where(is_bg)[0]
    
    if is_glass.sum() == 0:
        print("WARNING: No glass gaussians found!")
        glass_indices = torch.tensor([], dtype=torch.long, device=means3D.device)
    else:
        glass_indices = torch.where(is_glass)[0]
    
    means3D_bg = means3D[bg_indices] if len(bg_indices) > 0 else torch.empty((0, 3), device=means3D.device)
    means2D_bg = means2D[bg_indices] if len(bg_indices) > 0 else torch.empty((0, 2), device=means2D.device)
    opacity_bg = opacity[bg_indices] if len(bg_indices) > 0 else torch.empty((0, 1), device=opacity.device)
    
    means3D_glass = means3D[glass_indices] if len(glass_indices) > 0 else torch.empty((0, 3), device=means3D.device)
    means2D_glass = means2D[glass_indices] if len(glass_indices) > 0 else torch.empty((0, 2), device=means2D.device)
    opacity_glass = opacity[glass_indices] if len(glass_indices) > 0 else torch.empty((0, 1), device=opacity.device)
    
    if shs is not None:
        shs_bg = shs[bg_indices] if len(bg_indices) > 0 else None
        shs_glass = shs[glass_indices] if len(glass_indices) > 0 else None
        print(f"Background SHs shape: {shs_bg.shape}")
        print(f"Glass SHs shape: {shs_glass.shape}")
    else:
        shs_bg = None
        shs_glass = None
    
    if colors_precomp is not None:
        colors_precomp_bg = colors_precomp[bg_indices] if len(bg_indices) > 0 else None
        colors_precomp_glass = colors_precomp[glass_indices] if len(glass_indices) > 0 else None
    else:
        colors_precomp_bg = None
        colors_precomp_glass = colors_precomp_glass = torch.zeros_like(means3D_glass) if len(glass_indices) > 0 else None
    
    scales_bg = scales[bg_indices] if scales is not None and len(bg_indices) > 0 else None
    rotations_bg = rotations[bg_indices] if rotations is not None and len(bg_indices) > 0 else None
    cov3D_precomp_bg = cov3D_precomp[bg_indices] if cov3D_precomp is not None and len(bg_indices) > 0 else None
    
    scales_glass = scales[glass_indices] if scales is not None and len(glass_indices) > 0 else None
    rotations_glass = rotations[glass_indices] if rotations is not None and len(glass_indices) > 0 else None
    cov3D_precomp_glass = cov3D_precomp[glass_indices] if cov3D_precomp is not None and len(glass_indices) > 0 else None
    bg_results_tuple = rasterizer(
        means3D = means3D[is_bg],
        means2D = means2D[is_bg],
        shs = shs_bg,
        colors_precomp = colors_precomp_bg,
        opacities = opacity[is_bg],
        scales = scales[is_bg] if scales is not None else None,
        rotations = rotations[is_bg] if rotations is not None else None,
        cov3D_precomp = cov3D_precomp_bg
    )
    # bg_results_tuple: (rendered_image, radii, allmap)
    render_bg_rgb = bg_results_tuple[0]
    bg_allmap = bg_results_tuple[2]
    # 我们需要背景的深度，从 allmap 中取出 Expected Depth:
    render_bg_depth = (bg_allmap[0:1] / bg_allmap[1:2]) # Expected Depth / Alpha
    render_bg_depth = torch.nan_to_num(render_bg_depth, 0, 0)
    
    # ------------------------------------------
    # Pass 2: 渲染前景玻璃 (Foreground Glass Pass)
    # ------------------------------------------
    
    shs_glass = shs[is_glass] if shs is not None else None
    
    # 将玻璃颜色强制设为黑色（或全透明），只渲染几何形状
    colors_precomp_glass = torch.zeros_like(means3D[is_glass]) # 渲染黑色，但保持反射特性
    
    cov3D_precomp_glass = cov3D_precomp[is_glass] if cov3D_precomp is not None else None
    
    glass_results_tuple = rasterizer(
        means3D = means3D[is_glass],
        means2D = means2D[is_glass],
        shs = None,
        colors_precomp = colors_precomp_glass, 
        opacities = opacity[is_glass],
        scales = scales[is_glass] if scales is not None else None,
        rotations = rotations[is_glass] if rotations is not None else None,
        cov3D_precomp = cov3D_precomp_glass
    )
    # glass_results_tuple: (rendered_image, radii, allmap)
    glass_render_rgb = glass_results_tuple[0] # 玻璃自身的颜色/高光 (用于合成)
    glass_radii = glass_results_tuple[1]
    glass_allmap = glass_results_tuple[2]
    
    # ------------------------------------------
    # 3. 后处理 glass_allmap (提取几何信息)
    # ------------------------------------------
    
    render_alpha = glass_allmap[1:2]
    
    # 法线
    render_normal = glass_allmap[2:5]
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)

    # 深度
    render_depth_median = glass_allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    render_depth_expected = glass_allmap[0:1]
    render_depth_expected = (render_depth_expected / render_alpha)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    
    # surf_depth (用于 Refraction)
    surf_depth = render_depth_expected * (1-pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
    validate_refraction_inputs(
        render_bg_rgb, 
        render_bg_depth, 
        surf_depth, 
        render_normal, 
        render_alpha
    )
    # ------------------------------------------
    # 4. 屏幕空间折射处理 (Refraction)
    # ------------------------------------------
    
    refracted_bg = depth_aware_refraction(
        render_bg_rgb, 
        render_bg_depth, 
        surf_depth,        # 玻璃表面深度 (从 Pass 2 获得)
        render_normal,     # 玻璃法线 (从 Pass 2 获得)
        render_alpha, 
        glass_ior, 
        viewpoint_camera.image_height, 
        viewpoint_camera.image_width
    )

    # ------------------------------------------
    # 5. 最终合成 (Final Composition)
    # ------------------------------------------
    
    # 最终图像 = 扭曲的背景 * 玻璃Alpha + 玻璃自身颜色/高光 + 原背景 * (1 - 玻璃Alpha)
    final_render = apply_refraction_composition(
        refracted_bg,
        glass_render_rgb,
        render_alpha,
        render_bg_rgb
    )
    # ------------------------------------------
    # 6. 返回结果 (Retained Values)
    # ------------------------------------------
    
    rets =  {"render": final_render,
             "viewspace_points": means2D,
             "visibility_filter" : glass_radii > 0, # 只用前景的 radii 来判断可见性
             "radii": glass_radii,
             "rend_alpha": render_alpha,
             "rend_normal": render_normal, 
             "surf_depth": surf_depth,     
            "refracted_bg": refracted_bg,
            "render_bg_rgb": render_bg_rgb,
            "glass_render_rgb": glass_render_rgb
    }
    
    # psedo surface normal for regularizations 
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    surf_normal = surf_normal * (render_alpha).detach()
    rets['surf_normal'] = surf_normal
    
    return rets