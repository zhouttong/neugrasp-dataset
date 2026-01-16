import bpy

from src.rd.modify_material import set_modify_table_material, set_modify_floor_material
from src.rd.render_utils import *


def blender_init_scene(code_root, log_root_dir, obj_texture_image_root_path, scene_type, urdfs_and_poses_dict,
                       round_idx, scene_id, check_seen_scene, material_type, gpuid, output_modality_dict):
    print("----------------渲染初始化场景中-------------")
    if scene_type == "pile":
        seed = 1143 + 830 + round_idx
    elif scene_type == "packed":
        seed = 111143 + 170 + round_idx
    else:
        seed = 43 + round_idx
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    DEVICE_LIST = [int(gpuid)]

    obj_texture_image_idxfile = "test_paths.txt"
    asset_root = code_root
    env_map_path = os.path.join(asset_root, "envmap_lib_test")
    real_table_image_root_path = os.path.join(asset_root, "realtable_test")
    real_floor_image_root_path = os.path.join(asset_root, "realfloor_test")

    emitter_pattern_path = os.path.join(asset_root, "pattern", "test_pattern.png")
    default_background_texture_path = os.path.join(asset_root, "texture", "texture_0.jpg")
    table_CAD_model_path = os.path.join(asset_root, "table_obj", "table.obj")

    output_root_path = os.path.join(log_root_dir,  scene_id)

    obj_uid_list = [str(uid) for uid in urdfs_and_poses_dict]
    obj_uid_list = [str(uid) for uid in urdfs_and_poses_dict]
    obj_scale_list = [value[0] for value in urdfs_and_poses_dict.values()]
    obj_quat_list = [value[1][[3, 0, 1, 2]] for value in urdfs_and_poses_dict.values()]

    obj_trans_list = []
    for value in urdfs_and_poses_dict.values():
        T = value[2]
        T = T + tsdf2blender_coord_T_shift
        obj_trans_list.append(T)

    # urdf_path_list = [os.path.join(value[3]) for value in
    #                   urdfs_and_poses_dict.values()]  # "/".join(code_root.split("/")[:-2]),
    urdf_path_list = []
    for value in urdfs_and_poses_dict.values():
        rel_path = value[3]  # 取出相对路径
        # 防止已经是绝对路径了(虽然我们清洗过，但为了保险)
        if not rel_path.startswith("/"):
            abs_path = os.path.join(code_root, rel_path)
        else:
            abs_path = rel_path
        urdf_path_list.append(abs_path)

    max_instance_num = 20

    if not os.path.exists(output_root_path):
        os.makedirs(output_root_path)

    # generate CAD model list
    CAD_model_list = generate_CAD_model_list(scene_type, urdf_path_list, obj_uid_list)

    renderer = BlenderRenderer(viewport_size_x=camera_width, viewport_size_y=camera_height, DEVICE_LIST=DEVICE_LIST)
    renderer.loadImages(emitter_pattern_path, env_map_path, real_table_image_root_path, real_floor_image_root_path,
                        obj_texture_image_root_path, obj_texture_image_idxfile, check_seen_scene)
    renderer.addEnvMap()
    renderer.addBackground(background_size, background_position, background_scale, default_background_texture_path)
    renderer.addMaterialLib(material_class_instance_pairs)  ###
    renderer.addMaskMaterial(max_instance_num)
    renderer.addNOCSMaterial()
    renderer.addNormalMaterial()

    renderer.clearModel()
    # set scene output path
    path_scene = output_root_path  # os.path.join(output_root_path, uuid.uuid4().hex, "init") ### "scene_"+str(
    # SCENE_NUM).zfill(4))
    if not os.path.exists(path_scene):
        os.makedirs(path_scene)

    # camera pose list, environment light list and background material_listz
    quaternion_list = []
    translation_list = []

    # environment map list
    env_map_id_list = []
    rotation_elur_z_list = []

    # background material list
    background_material_list = []

    # table material list
    table_material_list = []

    look_at = look_at_shift
    quat_list, trans_list, rot_list, position_list = genCameraPosition(look_at)


    rot_array = np.array(rot_list)  # (256, 3, 3)
    trans_array = np.array(trans_list)  # (256, 3, 1)
    cam_RT = np.concatenate([rot_array, trans_array], 2)
    zero_one = np.expand_dims([[0, 0, 0, 1]], 0).repeat(rot_array.shape[0], axis=0)
    cam_RT = np.concatenate([cam_RT, zero_one], 1)  # (256, 4, 4)

    T_wc_list = []


    def compute_opencv_lookat_rotation(cam_pos, target_pos):
        # 核心修改：增加 .flatten() 或 .reshape(-1)
        # 确保输入是 (3,) 而不是 (3,1)，防止 broadcasting 产生 3x3 矩阵
        cam_pos = np.array(cam_pos).flatten()
        target_pos = np.array(target_pos).flatten()

        up_world = np.array([0, 0, 1])  # 世界坐标系 Z 轴向上

        # 1. Forward (Z轴): 从相机指向物体
        z_axis = target_pos - cam_pos
        norm = np.linalg.norm(z_axis)
        if norm < 1e-6: return np.eye(3)  # 防止除零
        z_axis = z_axis / norm

        # 2. Right (X轴): Z轴 x 世界Up
        x_axis = np.cross(z_axis, up_world)
        norm = np.linalg.norm(x_axis)
        if norm < 1e-6:  # 万一相机在正头顶
            x_axis = np.array([1, 0, 0])
        else:
            x_axis = x_axis / norm

        # 3. Down (Y轴): Z轴 x X轴 (右手定则)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        # 构造旋转矩阵 [Col_X, Col_Y, Col_Z]
        # 现在每个轴都是 (3,)，stack 后就是 (3,3) 了
        R = np.column_stack((x_axis, y_axis, z_axis))
        return R
    # generate camera pose list
    for i in range(NUM_FRAME_PER_SCENE):
        quaternion = quat_list[i]  # Blender渲染用的四元数，保持不变
        translation = trans_list[i]  # (3,) 相机位置

        # [修改] 不再信任 quaternionToRotation 生成的矩阵
        # 而是根据位置，强制计算一个“完美的注视”旋转矩阵
        # 假设物体中心是 look_at (通常是 0,0,0)
        # 这里的 look_at 变量是你代码上面定义的
        R_wc = compute_opencv_lookat_rotation(translation, look_at)

        # 平移向量
        t_wc = np.array(translation).reshape(3, 1)

        # 构建 4x4 外参矩阵
        T_wc = np.eye(4)
        T_wc[:3, :3] = R_wc
        T_wc[:3, 3] = t_wc[:, 0]

        # 这里的 quaternion_list 依然存原始的 quaternion，
        # 保证 Blender 渲染图片时不受影响 (假设 Blender 渲染是对的)
        quaternion_list.append(quaternion)
        translation_list.append(translation)

        # 但是存到 npy 里的 Pose 已经是修正后的 OpenCV 格式了
        T_wc_list.append(T_wc)


    # 1. 转换成 numpy 数组 (24, 4, 4)
    camera_pose_array = np.array(T_wc_list)
    # 2. 保存 camera_pose.npy
    npy_path = os.path.join(output_root_path, "camera_pose.npy")
    np.save(npy_path, camera_pose_array)
    print(f"✅ Saved camera_pose.npy to {npy_path}")

    # 3. 保存 cam_pos_pc.txt (只取平移部分 x,y,z)
    np.savetxt(os.path.join(path_scene, "cam_pos_pc.txt"), np.array(position_list))
    print(f"✅ Saved cam_pos_pc.txt")

    flag_env_map = random.randint(0, len(renderer.env_map) - 1)
    flag_env_map_rot = random.uniform(-math.pi, math.pi)
    flag_realfloor = random.randint(0, len(renderer.realfloor_img_list) - 1)
    flag_realtable = random.randint(0, len(renderer.realtable_img_list) - 1)

    # generate environment map list
    env_map_id_list.append(flag_env_map)
    rotation_elur_z_list.append(flag_env_map_rot)

    # generate background material list
    if my_material_randomize_mode == 'raw':
        background_material_list.append(renderer.my_material['default_background'])
    else:
        material_selected = random.sample(renderer.my_material['background'], 1)[
            0]  ### renderer.my_material['background'][1]
        background_material_list.append(material_selected)
        material_selected = random.sample(renderer.my_material['table'], 1)[0]  ### renderer.my_material['table'][0]
        table_material_list.append(material_selected)

    # read objects from floder
    meta_output = {}
    select_model_list = []
    select_model_list_other = []
    select_model_list_transparent = []
    select_model_list_dis = []
    select_number = 1

    for item in CAD_model_list:
        if item in ['other']:
            test = CAD_model_list[item]
            for model in test:
                select_model_list.append(model)
        else:
            raise ValueError("No such category!")

    # table model
    renderer.loadModel(table_CAD_model_path)
    obj = bpy.data.objects['table']
    # resize table, unit: m
    class_scale = 0.001
    obj.scale = (class_scale, class_scale, class_scale)
    y_transform = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    transform = y_transform  # z_transform @ y_transform
    obj_world_pose_quat = quaternionFromRotMat(transform)
    obj_world_pose_T_shift = np.array([0, 0, -0.0751])
    obj_world_pose_T = obj_world_pose_T_shift  ### np.array([cam_pose_T[0],cam_pose_T[1],0]) + obj_world_pose_T_shift
    setModelPosition(obj, obj_world_pose_T, obj_world_pose_quat)
    obj_world_pose_T_shift = np.array([0, 0, 0])
    obj_world_pose_T = obj_world_pose_T_shift  ### np.array([cam_pose_T[0],cam_pose_T[1],0]) + obj_world_pose_T_shift
    # setModelPosition(obj, obj_world_pose_T, obj_world_pose_quat)
    bpy.ops.mesh.primitive_plane_add(size=1., enter_editmode=False, align='WORLD', location=obj_world_pose_T)
    bpy.ops.rigidbody.object_add()
    bpy.context.object.rigid_body.type = 'PASSIVE'
    bpy.context.object.rigid_body.collision_shape = 'BOX'
    obj = bpy.data.objects['Plane']
    obj.name = 'tableplane'
    obj.data.name = 'tableplane'
    obj.scale = (0.898, 1.3, 1.)
    ###

    instance_id = 1
    # set object parameters
    imported_obj_name_list = []
    for model in select_model_list:
        instance_path = model[0]
        class_name = model[1]
        instance_uid = model[2]
        instance_folder = model[0].split('/')[-1][:-4]
        instance_name = str(
            instance_id) + "_" + class_name + "_" + instance_folder + "_" + instance_uid  ### class_folder + "_" + instance_folder

        material_type_in_mixed_mode = generate_material_type(instance_name, class_material_pairs,
                                                             instance_material_except_pairs,
                                                             instance_material_include_pairs,
                                                             material_class_instance_pairs, material_type)

        # download CAD model and rename
        renderer.loadModel(instance_path)
        import_obj_name = instance_folder  # bpy.data.objects.keys()["instance_folder"]

        # print(import_obj_name)
        # raise
        obj = bpy.data.objects[import_obj_name]
        obj.name = instance_name
        obj.data.name = instance_name

        obj_world_pose_T = obj_trans_list[instance_id - 1]  ### obj_pose_list[instance_id-1][:3,3]
        obj_world_pose_quat = obj_quat_list[instance_id - 1]  ### quaternionFromRotMat(obj_world_pose_R)
        setModelPosition(obj, obj_world_pose_T, obj_world_pose_quat)

        # set object as rigid body
        setRigidBody(obj)

        # set material
        renderer.set_material_randomize_mode(class_material_pairs, my_material_randomize_mode, obj,
                                             material_type_in_mixed_mode)

        # generate meta file
        class_scale = obj_scale_list[
            instance_id - 1]  ### random.uniform(g_synset_name_scale_pairs[class_name][0], g_synset_name_scale_pairs[class_name][1])
        obj.scale = (class_scale, class_scale, class_scale)

        # query material type
        material_class_id = None
        for key in material_class_instance_pairs:
            if material_type_in_mixed_mode == 'raw':
                material_class_id = material_class_id_dict[material_type_in_mixed_mode]
                break
            elif material_type_in_mixed_mode in material_class_instance_pairs[key]:
                material_class_id = material_class_id_dict[key]
                break
        if material_class_id == None:
            raise ValueError("material_class_id error!")

        meta_output[str(instance_id)] = [  # str(g_synset_name_label_pairs[class_name]),
            ### class_folder,
            str(instance_folder),
            ### str(class_scale),
            str(material_class_id),  ###str(material_name_label_pairs[material_type_in_mixed_mode])]
            str(material_type_id_dict[material_type_in_mixed_mode])
        ]

        instance_id += 1

    if output_modality_dict['IR'] or output_modality_dict['RGB']:
        renderer.setEnvMap(env_map_id_list[0], rotation_elur_z_list[0])
        # pick real floor image
        selected_realfloor_img = renderer.realfloor_img_list[flag_realfloor]

        # pcik real table image
        selected_realtable_img = renderer.realtable_img_list[flag_realtable]
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj.name.split('_')[0] == 'background':
                if obj.name == 'background_0':
                    set_modify_floor_material(obj, background_material_list[0],
                                              selected_realfloor_img)  ### renderer.realfloor_img_list)
                else:
                    background_0_obj = bpy.data.objects['background_0']
                    obj.active_material = background_0_obj.material_slots[0].material
            elif obj.type == "MESH" and obj.name == 'table':
                set_modify_table_material(obj, table_material_list[0],
                                          selected_realtable_img)  ### renderer.realtable_img_list)
            elif obj.type == "MESH" and obj.name == 'tableplane':
                table_obj = bpy.data.objects['table']
                obj.active_material = table_obj.material_slots[0].material

    return renderer, quaternion_list, translation_list, path_scene  # , obj_trans_list, obj_quat_list


def blender_update_sceneobj(obj_name_list, obj_trans_list, obj_quat_list, obj_uid_list):
    for obj_name in bpy.data.objects.keys():
        obj = bpy.data.objects[obj_name]
        if obj.type == 'MESH' and obj_name[0:10] != "background" and obj_name not in ['camera_l', 'camera_r',
                                                                                      'light_emitter', 'table',
                                                                                      'tableplane']:
            obj_uid = obj_name.split("_")[-1]
            if obj_uid not in obj_uid_list:
                print("[V]blender_update_sceneobj: obj_uid [not in] obj_uid_list: ", obj_name, obj_name_list, obj_uid,
                      obj_uid_list)
                obj.hide_render = True
            else:
                obj.hide_render = False
                obj_world_pose_T = obj_trans_list[obj_uid_list.index(obj_uid)] + tsdf2blender_coord_T_shift
                obj_world_pose_quat = obj_quat_list[obj_uid_list.index(obj_uid)]
                print("[V]blender_update_sceneobj: obj_uid [in] obj_uid_list: ", obj_name, obj_name_list, obj_uid,
                      obj_uid_list, obj_world_pose_T, obj_world_pose_quat)
                setModelPosition(obj, obj_world_pose_T, obj_world_pose_quat)


def blender_render(renderer, quaternion_list, translation_list, path_scene, render_frame_list, output_modality_dict,
                   camera_focal, is_init=False):
    print("----------------渲染场景相关参数中-------------")


    # set the key frame
    scene = bpy.data.scenes['Scene']

    camera_fov = 2 * math.atan(camera_width / (2 * camera_focal))

    fx = camera_focal
    fy = camera_focal
    cx = camera_width / 2
    cy = camera_height / 2

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    print("Camera intrinsic matrix K:\n", K)

    log_root = os.path.dirname(path_scene)
    scene_id = os.path.basename(path_scene)

    bg_root = log_root  # 或者你手动指定一个路径
    bg_scene_dir = os.path.join(bg_root, scene_id, "rgb_bg")

    if not os.path.exists(bg_scene_dir):
        os.makedirs(bg_scene_dir)
        print(f"正在生成背景图: {bg_scene_dir}")

        # B. 隐藏所有前景物体 (Table 和 Background 除外)
        hidden_objects = []
        for obj in bpy.data.objects:
            if obj.type == 'MESH':
                # 如果不是背景、不是桌子、不是相机灯光，那就是前景物体
                if (not obj.name.startswith('background') and
                        not obj.name.startswith('table') and
                        obj.name not in ['camera_l', 'camera_r', 'light_emitter', 'Plane']):  # Plane是tableplane

                    if not obj.hide_render:  # 如果本来就是显示的
                        obj.hide_render = True
                        hidden_objects.append(obj)

        # C. 渲染循环
        renderer.render_mode = "RGB"
        if is_init:
            renderer.src_energy_for_rgb_render = bpy.data.worlds["World"].node_tree.nodes["Background"].inputs[
                1].default_value

        for i in range(0,24): # 16 17 18 19 的背景图
            renderer.setCamera(quaternion_list[i], translation_list[i], camera_fov, baseline_distance)
            renderer.setLighting()

            camera = bpy.data.objects['camera_l']
            scene.camera = camera

            save_name = str(i).zfill(4)
            # 调用渲染函数
            renderer.render(save_name, bg_scene_dir)

        # D. 恢复物体显示
        for obj in hidden_objects:
            obj.hide_render = False
        print("✅ 背景图渲染完成")
    else:
        print("背景图已存在，跳过渲染。")


    # render IR image and RGB image
    if output_modality_dict['IR'] or output_modality_dict['RGB']:
        if is_init:
            renderer.src_energy_for_rgb_render = bpy.data.worlds["World"].node_tree.nodes["Background"].inputs[
                1].default_value

        for i in render_frame_list:
            renderer.setCamera(quaternion_list[i], translation_list[i], camera_fov, baseline_distance)
            renderer.setLighting()

            # render RGB image
            if output_modality_dict['RGB']:
                rgb_l_dir = os.path.join(path_scene, 'rgb_l')
                rgb_r_dir = os.path.join(path_scene, 'rgb_r')
                if not os.path.exists(rgb_l_dir):
                    os.makedirs(rgb_l_dir)
                if not os.path.exists(rgb_r_dir):
                    os.makedirs(rgb_r_dir)

                renderer.render_mode = "RGB"
                save_name = str(i).zfill(4)

                camera = bpy.data.objects['camera_l']
                scene.camera = camera
                renderer.render(save_name, rgb_l_dir)

                camera = bpy.data.objects['camera_r']  # 切换摄像机对象
                scene.camera = camera
                renderer.render(save_name, rgb_r_dir)

            # render IR image
            if output_modality_dict['IR']:
                ir_l_dir_path = os.path.join(path_scene, 'ir_l')
                if not os.path.exists(ir_l_dir_path):
                    os.makedirs(ir_l_dir_path)
                ir_r_dir_path = os.path.join(path_scene, 'ir_r')
                if not os.path.exists(ir_r_dir_path):
                    os.makedirs(ir_r_dir_path)

                renderer.render_mode = "IR"
                camera = bpy.data.objects['camera_l']
                scene.camera = camera
                save_path = ir_l_dir_path
                save_name = str(i).zfill(4)
                renderer.render(save_name, save_path)

                camera = bpy.data.objects['camera_r']
                scene.camera = camera
                save_path = ir_r_dir_path
                save_name = str(i).zfill(4)
                renderer.render(save_name, save_path)

    # render normal map and depth map
    if output_modality_dict['Normal']:
        # set normal as material
        for obj in bpy.data.objects:
            if obj.type == 'MESH':
                obj.data.materials.clear()
                obj.active_material = renderer.my_material["normal"]

        # render normal map
        for i in render_frame_list:
            renderer.setCamera(quaternion_list[i], translation_list[i], camera_fov, baseline_distance)

            normal_dir_path = os.path.join(path_scene, 'normal')
            if not os.path.exists(normal_dir_path):
                os.makedirs(normal_dir_path)
            depth_dir_path = os.path.join(path_scene, 'depth')
            if not os.path.exists(depth_dir_path):
                os.makedirs(depth_dir_path)

            renderer.render_mode = "Normal"
            camera = bpy.data.objects['camera_l']
            scene.camera = camera
            save_path = normal_dir_path
            save_name = str(i).zfill(4)
            renderer.render(save_name, save_path)

    context = bpy.context
    for ob in context.selected_objects:
        ob.animation_data_clear()
