#####################################################################################
# 
# 
# 
# 
# 
#####################################################################################

import torch
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    if len(cam_info.image.split()) > 3:
        resized_image_rgb = torch.cat([PILtoTorch(im, resolution) for im in cam_info.image.split()[:3]], dim=0)
        loaded_mask = PILtoTorch(cam_info.image.split()[3], resolution)
        gt_image = resized_image_rgb
    else:
        resized_image_rgb = PILtoTorch(cam_info.image, resolution)
        loaded_mask = None
        gt_image = resized_image_rgb

    glass_depth = None
    glass_normal = None
    bg_depth = None
    gt_alpha_mask = None

    if hasattr(cam_info, 'glass_depth') and cam_info.glass_depth is not None:
        glass_depth = torch.nn.functional.interpolate(
            cam_info.glass_depth.unsqueeze(0), 
            size=resolution[::-1],  # (H, W)
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)

    if hasattr(cam_info, 'glass_normal') and cam_info.glass_normal is not None:
        glass_normal = torch.nn.functional.interpolate(
            cam_info.glass_normal.unsqueeze(0), 
            size=resolution[::-1], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)

    if hasattr(cam_info, 'bg_depth') and cam_info.bg_depth is not None:
        bg_depth = torch.nn.functional.interpolate(
            cam_info.bg_depth.unsqueeze(0), 
            size=resolution[::-1], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)

    if hasattr(cam_info, 'gt_alpha_mask') and cam_info.gt_alpha_mask is not None:
        gt_alpha_mask = torch.nn.functional.interpolate(
            cam_info.gt_alpha_mask.unsqueeze(0), 
            size=resolution[::-1], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)
        # print(f"Loaded external mask with shape: {gt_alpha_mask.shape}")
    else:
        gt_alpha_mask = loaded_mask
        if gt_alpha_mask is not None:
            print(f"Using image alpha channel mask with shape: {gt_alpha_mask.shape}")
        else:
            print(f"Warning: No mask available for {cam_info.image_name}")

    return Camera(
        colmap_id=cam_info.uid, 
        R=cam_info.R, 
        T=cam_info.T, 
        FoVx=cam_info.FovX, 
        FoVy=cam_info.FovY, 
        image=gt_image, 
        gt_alpha_mask=gt_alpha_mask,  
        image_name=cam_info.image_name, 
        uid=id, 
        data_device=args.data_device,
        glass_depth=glass_depth,
        glass_normal=glass_normal, 
        bg_depth=bg_depth
    )

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry