import torch
import torch.nn.functional as F
import numpy as np

def validate_refraction_inputs(bg_rgb, bg_depth, glass_depth, glass_normal, glass_alpha):
    """
    验证折射输入的有效性
    """
    # 检查维度
    if bg_rgb.dim() not in [3, 4]:
        raise ValueError(f"bg_rgb should be 3D or 4D tensor, got {bg_rgb.dim()}D")
    
    if bg_depth.dim() not in [3, 4]:
        raise ValueError(f"bg_depth should be 3D or 4D tensor, got {bg_depth.dim()}D")
    
    if glass_depth.dim() not in [3, 4]:
        raise ValueError(f"glass_depth should be 3D or 4D tensor, got {glass_depth.dim()}D")
    
    if glass_normal.dim() not in [3, 4]:
        raise ValueError(f"glass_normal should be 3D or 4D tensor, got {glass_normal.dim()}D")
    
    if glass_alpha.dim() not in [3, 4]:
        raise ValueError(f"glass_alpha should be 3D or 4D tensor, got {glass_alpha.dim()}D")
    
    # 检查深度值合理性
    if torch.any(bg_depth < 0):
        print("Warning: bg_depth contains negative values")
    
    if torch.any(glass_depth < 0):
        print("Warning: glass_depth contains negative values")
    
    # 检查法线范围
    normal_norm = torch.norm(glass_normal, dim=-3 if glass_normal.dim() == 3 else -3)
    if torch.any(torch.abs(normal_norm - 1.0) > 0.1):
        print("Warning: glass_normal may not be normalized")
    
    # 检查alpha范围
    if torch.any(glass_alpha < 0) or torch.any(glass_alpha > 1):
        print("Warning: glass_alpha values outside [0, 1] range")
    
    return True

def compute_snell_refraction(view_dir, normal, ior_ratio):
    """
    根据斯涅尔定律计算折射方向
    """
    view_dir = F.normalize(view_dir, dim=-1)
    normal = F.normalize(normal, dim=-1)
    
    cos_theta = torch.sum(view_dir * normal, dim=-1, keepdim=True)
    sin_theta_sq = 1.0 - cos_theta**2
    
    # 检查全反射条件
    sin_phi_sq = (ior_ratio**2) * sin_theta_sq
    total_reflection = sin_phi_sq > 1.0
    
    cos_phi = torch.sqrt(1.0 - sin_phi_sq)
    refract_dir = ior_ratio * view_dir + (ior_ratio * cos_theta - cos_phi) * normal
    
    # 对于全反射的情况，使用反射而不是折射
    refract_dir[total_reflection] = view_dir[total_reflection] - 2 * cos_theta[total_reflection] * normal[total_reflection]
    
    return F.normalize(refract_dir, dim=-1)

def apply_refraction_composition(warped_bg, glass_render_rgb, render_alpha, render_bg_rgb):
    """
    应用折射mask合成最终图像
    """
    render_alpha = torch.clamp(render_alpha, 0.0, 1.0)
    # 最终合成: 扭曲背景 + 玻璃高光，通过alpha混合
    final_render = (warped_bg + glass_render_rgb) * render_alpha + render_bg_rgb * (1.0 - render_alpha)
    final_render = torch.clamp(final_render, 0.0, 1.0)
    
    return final_render

def compute_refraction_quality_metrics(warped_bg, original_bg, glass_alpha):
    """
    计算折射质量指标
    """
    metrics = {}
    mask = glass_alpha > 0.1
    
    if mask.sum() > 0:
        # 扭曲差异
        diff = torch.abs(warped_bg - original_bg)
        metrics['refraction_mean_diff'] = diff[:, mask].mean().item()
        metrics['refraction_max_diff'] = diff[:, mask].max().item()
        # 边缘保持指标
        warped_edges = torch.abs(warped_bg[:, :, 1:] - warped_bg[:, :, :-1])
        original_edges = torch.abs(original_bg[:, :, 1:] - original_bg[:, :, :-1])
        edge_similarity = 1.0 - torch.abs(warped_edges - original_edges).mean()
        metrics['edge_preservation'] = edge_similarity.item()
    
    return metrics

def optimize_ior_parameters(glass_ior, warped_bg, gt_image, glass_alpha, learning_rate=0.001):
    """
    优化IOR参数（实验性功能）
    """
    optimizable_ior = glass_ior.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([optimizable_ior], lr=learning_rate)
    
    # 计算当前损失（只在玻璃区域）
    mask = glass_alpha > 0.1
    if mask.sum() > 0:
        loss = F.mse_loss(warped_bg[:, mask], gt_image[:, mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return optimizable_ior.detach(), loss.item()
    
    return glass_ior, 0.0

def create_refraction_visualization(warped_bg, original_bg, glass_alpha, render_normal):
    """
    创建折射效果可视化
    """
    diff = torch.abs(warped_bg - original_bg)
    diff_normalized = diff / (diff.max() + 1e-8)
    normal_viz = (render_normal * 0.5 + 0.5) * glass_alpha
    viz = torch.cat([
        original_bg,
        warped_bg, 
        diff_normalized,
        normal_viz
    ], dim=-1)  # 水平拼接
    
    return viz