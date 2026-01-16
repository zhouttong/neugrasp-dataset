import collections
import os
import sys
import uuid
import time
import argparse
import shutil
from pathlib import Path

import cv2
import scipy.signal as signal
import mcubes
import open3d as o3d
import pandas as pd
import numpy as np
from colorama import Fore
from tqdm import tqdm
from scipy.spatial.transform import Rotation



from src.gd import io, vis
from src.gd.grasp import *
from src.gd.simulation_data import ClutterRemovalSimData
from src.gd.utils.transform import Transform
from src.rd.render import blender_init_scene, blender_render, blender_update_sceneobj
from src.gd.io import write_sensor_data

# ================= 配置修改 =================
OBJECT_COUNT_LAMBDA = 4
MAX_CONSECUTIVE_FAILURES = 2
GRASPS_PER_SCENE = 120  # 120

State = collections.namedtuple("State", ["tsdf", "pc"])


class Label:
    SUCCESS = 1
    FAILURE = 0


def copydirs(from_file, to_file):
    if not os.path.exists(to_file):
        os.makedirs(to_file)
    files = os.listdir(from_file)
    for f in files:
        if os.path.isdir(from_file + '/' + f):
            copydirs(from_file + '/' + f, to_file + '/' + f)
        else:
            shutil.copy(from_file + '/' + f, to_file + '/' + f)


def run(
        grasp_plan_fn,
        logdir,
        description,
        scene,
        object_set,
        num_objects=5,
        n=6,
        N=None,
        seed=1,
        sim_gui=False,
        rviz=False,
        mycount=0,
        renderer_root_dir="",
        gpuid=None,
        args=None,
        render_frame_list=[],
        scene_o3d_vis=False,
        # gen_scene_descriptor=True,
        # load_scene_descriptor=False
):
    output_modality_dict = {'RGB': 1,
                            'IR': 1,
                            'NOCS': 1,
                            'Mask': 1,
                            'Normal': 1}
    # output_modality_dict = {'RGB': 0,
    #                         'IR': 0,
    #                         'NOCS': 0,
    #                         'Mask': 0,
    #                         'Normal': 0}

    base_seed = int(time.time())

    scene_id = uuid.uuid4().hex

    # 使用 mycount 参与随机种子生成，确保每轮不一样但可复现
    current_seed = base_seed + mycount

    # 初始化仿真
    sim = ClutterRemovalSimData(scene, object_set, gui=sim_gui, seed=current_seed,
                                renderer_root_dir=renderer_root_dir, args=args)

    # print("args.gen_scene_descriptor", args.gen_scene_descriptor)
    # print("args.load_scene_descriptor", args.load_scene_descriptor)
    urdfs_and_poses_dict,urdfs_and_poses_rest_list,raw_urdfs_and_poses_dict = sim.reset(num_objects, mycount)

    sim.save_state()

    timings = {}
    timings["integration"] = 0

    # 获取 TSDF 和点云
    gt_tsdf, pc, _ = sim.acquire_tsdf(n=n, N=N)

    if args.method == "datagenerate":
        grasp_plan_fn.bind_sim(sim)

        grasps, timings["planning"], labels = grasp_plan_fn(
            render_frame_list, scene_id, GRASPS_PER_SCENE, gt_tsdf
        )
    else:
        raise NotImplementedError

    if 1 not in labels:
        print(
            f"[I] {Fore.YELLOW}{scene_id} No successful grasp (label=1) in Round {mycount}. Exiting function.{Fore.RESET}")
        return
    success_count = labels.count(1)
    print(
        f"[I] {Fore.GREEN}{success_count}{Fore.RESET} successful grasps (out of {len(grasps)}) found in Round {mycount}")

    logger = Logger(args.log_root_dir, logdir, description, mycount, scene_id, object_set)

    logger.log_mesh_pose_list(  urdfs_and_poses_rest_list, scene_id)

    for grasp, label in zip(grasps, labels):
        logger.log_grasp(
            scene_id=scene_id,
            grasp=grasp,
            label=label
        )

    # Blender 渲染部分
    renderer, quaternion_list, translation_list, path_scene = blender_init_scene(
        renderer_root_dir,
        args.log_root_dir,
        args.obj_texture_image_root_path,
        scene, urdfs_and_poses_dict,
        mycount,
        scene_id,
        False,
        args.material_type, gpuid,
        output_modality_dict
    )

    grasp_plan_fn.path_scene = Path(path_scene)
    path_scene = Path(args.log_root_dir, scene_id)

    render_finished = False
    render_fail_times = 0
    while not render_finished and render_fail_times < 3:
        try:
            blender_render(renderer, quaternion_list, translation_list, path_scene, render_frame_list,
                           output_modality_dict, args.camera_focal, is_init=True)
            render_finished = True
        except:
            render_fail_times += 1
    if not render_finished:
        raise RuntimeError("Blender render failed for 3 times.")

    if scene_o3d_vis:
        o3d.visualization.draw_geometries([pc])

    if rviz:
        vis.clear()
        vis.draw_workspace(sim.size)
        vis.draw_points(np.asarray(pc.points))

    # grasp_plan_fn.log_other(render_frame_list, scene_id, quaternion_list, translation_list)

    logger.log_tsdf(gt_tsdf, pc, scene_id)



    import gc
    gc.collect()


class DataGenerate:
    def __init__(self, args=None, debug_dir=None):
        self.path_scene = None
        self.set_params(args)
        self.sim = None
        self.grasp_screenshot_count = 0

    def bind_sim(self, sim):
        self.sim = sim

    def set_params(self, args):
        self.args = args or argparse.Namespace()
        self.scene = getattr(self.args, "scene", "pile")
        self.object_set = getattr(self.args, "object_set", "blocks")
        self.sim_gui = getattr(self.args, "sim_gui", False)
        # 默认值
        self.num_grasps = getattr(self.args, "num_grasps", GRASPS_PER_SCENE)
        self.finger_depth = 0.05
        self.root = Path(getattr(self.args, "data_root", "./dataset"), self.scene)
        # print("------------------, self.root", self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pbar = tqdm(total=self.num_grasps, desc="生成抓取数据")

    def log_other(self, render_frame_list, scene_id, quaternion_list=None, translation_list=None):
        n = len(render_frame_list)
        rgb_imgs, depth_imgs, seg_imgs, extrinsics = self.render_images(n, render_frame_list, quaternion_list,
                                                                        translation_list)

        # 存储原始数据
        scenes_dir = self.path_scene / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)

        path = scenes_dir / "images_info.npz"
        np.savez_compressed(path, depth_imgs=depth_imgs, extrinsics=extrinsics)

    def render_images(self, n, render_frame_list, quaternion_list, translation_list):
        height, width = self.sim.camera.intrinsic.height, self.sim.camera.intrinsic.width

        extrinsics4_4 = np.empty((n, 4, 4), np.float32)
        rgb_imgs = np.empty((n, height, width, 3), np.uint8)
        depth_imgs = np.empty((n, height, width), np.float32)
        seg_imgs = np.empty((n, height, width), np.int32)

        for idx, i in enumerate(render_frame_list):
            quat = quaternion_list[i]
            trans = translation_list[i]
            rot = Rotation.from_quat(quat)
            extrinsic = Transform(rot, trans)

            extrinsics4_4[idx] = extrinsic.as_matrix()
            rgb, depth, seg = self.sim.camera.render(extrinsic)
            rgb_imgs[idx] = rgb
            depth_imgs[idx] = depth
            seg_imgs[idx] = seg

        # extrinsics_dir = self.path_scene
        # extrinsics_dir.mkdir(parents=True, exist_ok=True)
        # path = extrinsics_dir / "extrinsics_render_frame_list.npz"
        # np.savez_compressed(
        #     path,
        #     extrinsics=extrinsics4_4,
        #     frame_names=np.array(render_frame_list),
        # )
        return rgb_imgs, depth_imgs, seg_imgs, extrinsics4_4

    def generate_grasp_data(self, render_frame_list, scene_id, n_grasp):

        tsdf, pc, _ = self.sim.acquire_tsdf(len(render_frame_list))

        points = np.asarray(pc.points)
        if len(points) > 0:
            lower_bound = points.min(axis=0) - 0.01
            upper_bound = points.max(axis=0) + 0.01
            bbox = o3d.geometry.AxisAlignedBoundingBox(lower_bound, upper_bound)
            pc = pc.crop(bbox)

        grasps, labels = [], []

        # [修改] 使用传入的 n_grasp (120) 作为目标次数
        target_attempts = n_grasp

        # [修改] 刷新进度条的总数以匹配当前要求
        self.pbar.total = target_attempts
        self.pbar.refresh()

        print(f"--- {self.scene} [Scene {scene_id}] 本轮目标: 尝试 {target_attempts} 次抓取 ---")

        attempts = 0
        # [修改] 循环逻辑：只要尝试次数没到 120 就继续
        while attempts < target_attempts:
            attempts += 1

            self.sim.restore_state()
            pos, normal = self.sample_grasp_point(pc)
            grasp, label = self.evaluate_grasp_point(pc, pos, normal)

            # 4. 过滤无效抓取 (宽度异常通常意味着碰撞检测或IK的问题，不属于有效尝试)
            if grasp.width is None:  # or grasp.width == 1.0:
                # 当前逻辑：消耗了一次 attempts，但不记录数据。
                continue

            # 5. 记录抓取（无论成功或失败）
            grasps.append(grasp)
            labels.append(label)

            # 6. 更新全局进度条
            self.pbar.update(1)

            # (可选) 打印当前进度
            # print(f"已收集: {len(grasps)} (总尝试: {attempts}/{target_attempts})")

        return grasps, tsdf, labels

    @staticmethod
    def camera_on_sphere(origin, radius, theta, phi):
        trans = np.array([
            radius * np.sin(theta) * np.cos(phi),
            radius * np.sin(theta) * np.sin(phi),
            radius * np.cos(theta),
        ])
        pos = origin.translation + trans
        up = np.array([0.0, 0.0, 1.0])
        z_axis = pos - origin.translation
        z_axis /= np.linalg.norm(z_axis)
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rot = Rotation.from_matrix(np.vstack((x_axis, y_axis, z_axis)).T)
        return Transform(rot, pos)

    def sample_grasp_point(self, point_cloud, eps=0.1):
        points = np.asarray(point_cloud.points)
        normals = np.asarray(point_cloud.normals)

        if len(points) == 0:
            return np.array([self.sim.size / 2, self.sim.size / 2, 0.1]), np.array([0, 0, 1])

        ok = False
        while not ok:
            idx = np.random.randint(len(points))
            point, normal = points[idx], normals[idx]
            ok = normal[2] > -0.1
        grasp_depth = np.random.uniform(-eps * self.finger_depth, (1.0 + eps) * self.finger_depth)
        point = point + normal * grasp_depth
        return point, normal

    def evaluate_grasp_point(self, pc, pos, normal, num_rotations=6):
        z_axis = -normal
        x_axis = np.r_[1.0, 0.0, 0.0]
        if np.isclose(np.abs(np.dot(x_axis, z_axis)), 1.0, 1e-4):
            x_axis = np.r_[0.0, 1.0, 0.0]
        y_axis = np.cross(z_axis, x_axis)
        x_axis = np.cross(y_axis, z_axis)

        R = Rotation.from_matrix(np.vstack((x_axis, y_axis, z_axis)).T)

        yaws = np.linspace(0.0, np.pi, num_rotations)
        outcomes, widths = [], []
        for yaw in yaws:
            ori = R * Rotation.from_euler("z", yaw)
            self.sim.restore_state()
            candidate = Grasp(Transform(ori, pos), width=self.sim.gripper.max_opening_width)
            result, _ = self.sim.execute_grasp(pc, candidate, remove=False)
            outcome = result[0]
            width = result[1]
            outcomes.append(outcome)
            widths.append(width)

        successes = (np.asarray(outcomes) == Label.SUCCESS).astype(float)

        if np.sum(successes):
            peaks, properties = signal.find_peaks(x=np.r_[0, successes, 0], height=1, width=1)
            if len(peaks) > 0:
                idx_of_widest_peak = peaks[np.argmax(properties["widths"])] - 1
                ori = R * Rotation.from_euler("z", yaws[idx_of_widest_peak])
                width = widths[idx_of_widest_peak]
            else:
                idx = np.argmax(successes)
                ori = R * Rotation.from_euler("z", yaws[idx])
                width = widths[idx]
        else:
            ori = R * Rotation.from_euler("z", yaws[-1])
            width = widths[-1]

        # 返回抓取配置和结果标签（0或1）
        return Grasp(Transform(ori, pos), width), int(np.max(outcomes))

    def __call__(self, render_frame_list, scene_id, n_grasp, gt_tsdf):
        assert self.sim is not None, "DataGenerate has no sim bound"
        t0 = time.time()
        # n_grasp 会传入 120
        grasps, pre_tsdf, labels = self.generate_grasp_data(
            render_frame_list, scene_id, n_grasp
        )
        toc = time.time() - t0
        return grasps, toc, labels

    def close(self):
        self.pbar.close()

    # create_mesh_box, plot_gripper_pro_max, visualize_success_grasps 方法保持不变...
    def create_mesh_box(self, width, height, depth, dx=0, dy=0, dz=0):
        box = o3d.geometry.TriangleMesh()
        vertices = np.array([[0, 0, 0], [width, 0, 0], [0, 0, depth], [width, 0, depth],
                             [0, height, 0], [width, height, 0], [0, height, depth], [width, height, depth]])
        vertices[:, 0] += dx
        vertices[:, 1] += dy
        vertices[:, 2] += dz
        triangles = np.array([[4, 7, 5], [4, 6, 7], [0, 2, 4], [2, 6, 4],
                              [0, 1, 2], [1, 3, 2], [1, 5, 7], [1, 7, 3],
                              [2, 3, 7], [2, 7, 6], [0, 4, 1], [1, 4, 5]])
        box.vertices = o3d.utility.Vector3dVector(vertices)
        box.triangles = o3d.utility.Vector3iVector(triangles)
        return box

    def plot_gripper_pro_max(self, center, R, width, depth, score=1, color=None):
        height, finger_width, tail_length, depth_base = 0.004, 0.004, 0.04, 0.02
        if color is not None:
            color_r, color_g, color_b = color
        else:
            color_r, color_g, color_b = score, 0, 1 - score

        left = self.create_mesh_box(depth + depth_base + finger_width, finger_width, height)
        right = self.create_mesh_box(depth + depth_base + finger_width, finger_width, height)
        bottom = self.create_mesh_box(finger_width, width, height)
        tail = self.create_mesh_box(tail_length, finger_width, height)

        left_points = np.array(left.vertices)
        left_points[:, 0] -= depth_base + finger_width
        left_points[:, 1] -= width / 2 + finger_width
        left_points[:, 2] -= height / 2

        right_points = np.array(right.vertices)
        right_points[:, 0] -= depth_base + finger_width
        right_points[:, 1] += width / 2
        right_points[:, 2] -= height / 2

        bottom_points = np.array(bottom.vertices)
        bottom_points[:, 0] -= finger_width + depth_base
        bottom_points[:, 1] -= width / 2
        bottom_points[:, 2] -= height / 2

        tail_points = np.array(tail.vertices)
        tail_points[:, 0] -= tail_length + finger_width + depth_base
        tail_points[:, 1] -= finger_width / 2
        tail_points[:, 2] -= height / 2

        # 合并顶点需要处理索引偏移，这里简略保留原逻辑或确保create_mesh_box正确
        # 为确保代码能跑，这里保留你原来的逻辑，但需要注意 create_mesh_box 返回的是独立的 mesh
        # 简单拼接逻辑:
        all_verts = [left_points, right_points, bottom_points, tail_points]
        all_tris = [np.asarray(left.triangles), np.asarray(right.triangles), np.asarray(bottom.triangles),
                    np.asarray(tail.triangles)]

        final_verts = []
        final_tris = []
        offset = 0
        for v, t in zip(all_verts, all_tris):
            final_verts.append(v)
            final_tris.append(t + offset)
            offset += len(v)
        vertices = np.concatenate(final_verts, axis=0)
        triangles = np.concatenate(final_tris, axis=0)

        rotate_minus_90_y = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        vertices = np.dot(rotate_minus_90_y, vertices.T).T
        vertices = np.dot(R, vertices.T).T + center
        colors = np.array([[color_r, color_g, color_b] for _ in range(len(vertices))])

        gripper = o3d.geometry.TriangleMesh()
        gripper.vertices = o3d.utility.Vector3dVector(vertices)
        gripper.triangles = o3d.utility.Vector3iVector(triangles)
        gripper.vertex_colors = o3d.utility.Vector3dVector(colors)
        gripper.compute_vertex_normals()
        return gripper

    def visualize_success_grasps(self, grasp, labels, pc, scene_id, n_grasp, save_dir):
        # 保持你的可视化代码不变
        vis_elements = []
        pc.paint_uniform_color([0.5, 0.5, 0.5])
        vis_elements.append(pc)
        world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        vis_elements.append(world_frame)
        center = grasp.pose.translation
        R = grasp.pose.rotation.as_matrix()
        width = grasp.width
        depth = 0.02
        gripper_mesh = self.plot_gripper_pro_max(center=center, R=R, width=width, depth=depth, score=1,
                                                 color=[1.0, 0.0, 0.0])
        vis_elements.append(gripper_mesh)
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=center)
        frame.rotate(R, center=center)
        vis_elements.append(frame)

        vis = o3d.visualization.Visualizer()
        window_name = f"成功抓取可视化 - 场景{scene_id} 抓取{n_grasp}"
        vis.create_window(window_name=window_name, width=1280, height=720)
        opt = vis.get_render_option()
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.point_size = 2.0
        opt.mesh_show_back_face = True
        for elem in vis_elements:
            vis.add_geometry(elem)
        vis.reset_view_point(True)
        vis.run()
        os.makedirs(save_dir, exist_ok=True)
        self.grasp_screenshot_count += 1
        save_path = os.path.join(save_dir, f"{scene_id}_{n_grasp}.png")
        vis.capture_screen_image(save_path)
        vis.destroy_window()


class Logger(object):
    def __init__(self, log_root_dir, expname, description, mycount, scene_id, object_set):
        self.logdir = Path( log_root_dir, scene_id)
        self.scenes_dir = self.logdir / "scenes"
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
        self.grasps_csv_path = self.logdir / "grasps.csv"
        self.object_set = object_set
        self._create_csv_files_if_needed()

    def log_mesh_pose_list(self, urdfs_and_poses_rest_list, scene_id):

        save_dir = os.path.join(self.logdir, "mesh_pose_list")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        file_name = f"{scene_id}.npz"
        save_path = os.path.join(save_dir, file_name)

        pc_list = []

        # print("-----urdfs_and_poses_rest_list----- (Processing...)",urdfs_and_poses_rest_list)

        # 2. 遍历输入列表
        # 你的输入数据结构: [绝对路径, 缩放, 4x4矩阵, UID]
        # 索引对应:         item[0], item[1], item[2], item[3]
        for item in urdfs_and_poses_rest_list:

            full_path = str(item[0])  # 绝对路径
            scale = item[1]  # 缩放
            pose_matrix = item[2]  # 4x4 矩阵

            # --- A. 路径清洗: 截取 data/urdfs 之后的部分 ---
            # 你的路径里包含 ".../data/assets/data/urdfs/..."
            if "data/urdfs" in full_path:
                rel_path = full_path[full_path.find("data/urdfs"):]
            else:
                rel_path = full_path

            # --- B. 后缀替换: .urdf -> _visual.obj ---
            # 你的目标格式是 _visual.obj
            if rel_path.endswith(".urdf"):
                rel_path = rel_path.replace(".urdf", "_visual.obj")

            # --- C. 构造最终条目 ---
            # 格式: [Relative_Path, Scale, 4x4_Matrix]
            entry = [
                rel_path,  # [0] 字符串
                scale,  # [1] 浮点数
                pose_matrix  # [2] 4x4 数组
            ]
            pc_list.append(entry)

        # 3. 保存为 .npz
        # 关键参数: key='pc', dtype=object
        np.savez(save_path, pc=np.array(pc_list, dtype=object))

        # print(f"✅ [NPZ Saved] 训练数据已保存: {save_path} (包含 {len(pc_list)} 个物体)")

    def _create_csv_files_if_needed(self):
        if not self.grasps_csv_path.exists():
            columns = [
                "scene_id",
                "qx",
                "qy",
                "qz",
                "qw",
                "x",
                "y",
                "z",
                "width",
                "label",
            ]
            io.create_csv(self.grasps_csv_path, columns)

    def log_grasp(self, scene_id, grasp, label):
        qx, qy, qz, qw = grasp.pose.rotation.as_quat()
        x, y, z = grasp.pose.translation
        width = grasp.width
        label = int(label)
        io.append_csv(
            self.grasps_csv_path,
            scene_id,
            qx, qy, qz, qw,
            x, y, z,
            width,
            label,
        )

    def log_tsdf(self, gt, pc, scene_id):
        tsdf_gt, pc_gt = gt.get_grid(), pc
        np.savez_compressed(self.scenes_dir /  f'{scene_id}.npz', grid=tsdf_gt)
        # o3d.io.write_point_cloud(str(self.scenes_dir /  f'{scene_id}.ply'), pc_gt)


class Data(object):
    def __init__(self, logdir):
        self.logdir = logdir
        self.rounds = pd.read_csv(logdir / "rounds.csv")
        self.grasps = pd.read_csv(logdir / "grasps.csv")

    def num_rounds(self):
        return len(self.rounds.index)

    def num_grasps(self):
        return len(self.grasps.index)

    def success_rate(self):
        return self.grasps["label"].mean() * 100

    def percent_cleared(self):
        df = (
            self.grasps[["round_id", "label"]]
            .groupby("round_id")
            .sum()
            .rename(columns={"label": "cleared_count"})
            .merge(self.rounds, on="round_id")
        )
        return df["cleared_count"].sum() / df["object_count"].sum() * 100

    def avg_planning_time(self):
        return self.grasps["planning_time"].mean()

    def read_grasp(self, i):
        scene_id, gripper_type, scale, grasp, label = io.read_grasp(self.grasps, i)
        score = self.grasps.loc[i, "score"]
        scene_data = np.load(self.logdir / "scenes" / (scene_id + ".npz"))
        return scene_data["points"], grasp, score, label