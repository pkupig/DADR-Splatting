#####################################################################################
# 
# 
# 
# 
# 
#####################################################################################

import cv2
import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
import torch
import OpenEXR
import Imath
import imageio
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    glass_depth: torch.Tensor
    bg_depth: torch.Tensor
    glass_normal: torch.Tensor
    gt_alpha_mask: torch.Tensor

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def read_exr_data(path: str) -> torch.Tensor:
    """
    1. 深度图：单通道
    2. 法线图：三通道，通道名是 'X','Y','Z'
    """
    try:
        exr = OpenEXR.InputFile(path)
        header = exr.header()
        channels = header['channels']
        channel_names = list(channels.keys())
        
        if len(channel_names) == 1 and (channel_names[0] == 'Z' or channel_names[0] == 'V'):
            depth_channel = channel_names[0]
            data = exr.channel(depth_channel, Imath.PixelType(Imath.PixelType.FLOAT))
            depth_map = np.frombuffer(data, dtype=np.float32).reshape(
                header['dataWindow'].max.y - header['dataWindow'].min.y + 1,
                header['dataWindow'].max.x - header['dataWindow'].min.x + 1
            )
            return torch.from_numpy(depth_map[np.newaxis, :, :].astype(np.float32))
        
        elif len(channel_names) == 3 and set(channel_names) == {'X', 'Y', 'Z'}:
            x_data = exr.channel('X', Imath.PixelType(Imath.PixelType.FLOAT))
            y_data = exr.channel('Y', Imath.PixelType(Imath.PixelType.FLOAT))
            z_data = exr.channel('Z', Imath.PixelType(Imath.PixelType.FLOAT))
            
            # (3, H, W)
            h = header['dataWindow'].max.y - header['dataWindow'].min.y + 1
            w = header['dataWindow'].max.x - header['dataWindow'].min.x + 1
            
            x_map = np.frombuffer(x_data, dtype=np.float32).reshape(h, w)
            y_map = np.frombuffer(y_data, dtype=np.float32).reshape(h, w)
            z_map = np.frombuffer(z_data, dtype=np.float32).reshape(h, w)
            
            return torch.stack([torch.from_numpy(x_map), 
                               torch.from_numpy(y_map), 
                               torch.from_numpy(z_map)]).float()
        
        else:
            raise ValueError(f"EXR通道异常: {channel_names} | 深度图需单通道 'Z'/'V'，法线图需 'X','Y','Z'")
    
    except Exception as e:
        print(f"EXR读取失败: {e} | 请确认文件类型（深度图/法线图）")
        return torch.zeros((1, 512, 512), dtype=torch.float32)


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, llffhold=8):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            file_path = frame["file_path"]
            if not file_path.endswith(extension):
                file_path += extension
            cam_name = os.path.join(path, file_path)
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            image_dir = Path(image_path).parent
            depth_path = os.path.join(image_dir.parent, "depth", image_name + ".exr")
            normal_path = os.path.join(image_dir.parent, "normals", image_name + ".exr")
            bg_depth_path = os.path.join(image_dir.parent, "bg_depth", image_name + ".exr")

            gt_depth = read_exr_data(depth_path)
            gt_normal = read_exr_data(normal_path)
            gt_bg_depth = read_exr_data(bg_depth_path) 
            gt_normal[1:, :, :] *= -1
            # rot_mat = torch.from_numpy(c2w[:3, :3]).float()
            # _, h, w = gt_normal.shape
            # normal_flat = gt_normal.view(3, -1)
            # normal_world = rot_mat @ normal_flat
            # gt_normal = normal_world.view(3, h, w)

            mask_path = os.path.join(image_dir.parent, "masks", image_name + ".png")

            if os.path.exists(mask_path):
                mask_image = Image.open(mask_path).convert("L") 
                gt_mask = np.array(mask_image) / 255.0
                gt_mask = gt_mask[:, :, np.newaxis]  # (H, W, 1)
                gt_alpha_mask = torch.from_numpy(gt_mask.astype(np.float32)).permute(2, 0, 1)  # (1, H, W)
            else:
                # 如果没有外部 mask，尝试从 RGBA 图像提取
                try:
                    print(f"Info: No external mask found for it.")
                    rgba_image = image.convert("RGBA")
                    im_data = np.array(rgba_image)
                    if im_data.shape[2] == 4:
                        gt_mask = im_data[:, :, 3:4] / 255.0
                        gt_alpha_mask = torch.from_numpy(gt_mask.astype(np.float32)).permute(2, 0, 1)
                    else:
                        # 创建默认 mask
                        h, w = image.size[1], image.size[0]
                        gt_alpha_mask = torch.ones((1, h, w), dtype=torch.float32)
                except Exception as e:
                    print(f"Error: {e}")
                    h, w = image.size[1], image.size[0]
                    gt_alpha_mask = torch.ones((1, h, w), dtype=torch.float32)
            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1],
                            glass_depth=gt_depth, bg_depth=gt_bg_depth, glass_normal=gt_normal, gt_alpha_mask=gt_alpha_mask))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        print("Reconstructing precision surface from glass_depth...")
        all_fg_xyz = []
        all_fg_rgb = []
        
        # 挑选 12 个视角（前、后、左、右、顶、底等）进行表面重建
        sample_indices = np.linspace(0, len(train_cam_infos) - 1, 12, dtype=int)
        
        for idx in sample_indices:
            c_info = train_cam_infos[idx]
            # depth 形状是 [H, W]，值是相机坐标系下的 Z
            depth = c_info.glass_depth.cpu().numpy() 
            img = c_info.image.permute(1, 2, 0).cpu().numpy()
            
            f_x = fov2focal(c_info.FovX, c_info.width)
            f_y = fov2focal(c_info.FovY, c_info.height)
            
            # 过滤无效深度（假设 0 为背景）
            mask = (depth > 0.1) & (depth < 10.0)
            v, u = np.where(mask)
            z = depth[mask]
            
            # 1. 像素坐标 -> 相机空间 XYZ
            x_c = (u - c_info.width * 0.5) * z / f_x
            y_c = (v - c_info.height * 0.5) * z / f_y
            z_c = z
            pts_cam = np.stack([x_c, y_c, z_c], axis=-1)
            
            # 2. 相机空间 -> 世界空间
            # 根据 cameras.py: R 和 T 是 World-to-Camera
            # P_world = R^T @ (P_cam - T)
            R_inv = c_info.R.T
            pts_world = (pts_cam - c_info.T) @ R_inv.T
            
            # 这里的采样步长根据你需要的点数调整，一般取 1/100
            step = max(1, len(pts_world) // 5000)
            all_fg_xyz.append(pts_world[::step])
            all_fg_rgb.append(img[v[::step], u[::step]])

        fg_xyz = np.concatenate(all_fg_xyz, axis=0)
        fg_rgb = np.concatenate(all_fg_rgb, axis=0)

        # ================= Part B: 背景初始化 (环境球区域) =================
        # 在 R=5.0 的球面上生成
        num_bg = 100000
        bg_phi = np.random.uniform(0, 2 * np.pi, num_bg)
        bg_theta = np.random.uniform(0, np.pi, num_bg)

        # 【核心修改】：把半径设大！比如 5.0 到 5.2 之间 (猴头半径才 1.0 左右)
        # 这样背景点就变成了远处的“天球”，不会干扰近处的猴头结构
        bg_r = 5.0 + (np.random.random(num_bg) - 0.5) * 0.2

        bg_x = bg_r * np.sin(bg_theta) * np.cos(bg_phi)
        bg_y = bg_r * np.sin(bg_theta) * np.sin(bg_phi)
        bg_z = bg_r * np.cos(bg_theta)
        bg_xyz = np.stack((bg_x, bg_y, bg_z), axis=1)

        # 采样背景图颜色
        bg_image_path = os.path.join(path, "env_map.png")
        if os.path.exists(bg_image_path):
            print(f"Sampling initial background colors from {bg_image_path}")
            bg_img = np.array(Image.open(bg_image_path))
            H, W, _ = bg_img.shape
            
            u = (bg_phi / (2 * np.pi)) 
            v = (bg_theta / np.pi) 
            
            px = np.clip((u * W).astype(np.int32), 0, W-1)
            py = np.clip((v * H).astype(np.int32), 0, H-1)
            
            if bg_img.dtype == np.uint8:
                bg_rgb = bg_img[py, px, :3] / 255.0
            else:
                bg_rgb = bg_img[py, px, :3]
        else:
            print("Warning: env_map.png not found, using random colors for background.")
            bg_rgb = np.random.random((num_bg, 3))

        # ============ Part C: 合并前景和背景点云 ============
        xyz = np.concatenate((fg_xyz, bg_xyz), axis=0)
        rgb = np.concatenate((fg_rgb, bg_rgb), axis=0)

        pcd = BasicPointCloud(points=xyz, colors=rgb, normals=np.zeros((xyz.shape[0], 3)))
        storePly(ply_path, xyz, rgb * 255)

    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo
}