"""
用 shortest_path 系统遍历整个场景
"""
import os, argparse, numpy as np, habitat_sim
from PIL import Image

def find_scene_and_config(data_root, scene_full_id):
    base_dir = os.path.join(data_root, "versioned_data", "hm3d-0.2", "hm3d")
    short_id = scene_full_id.split('-')[-1]
    scene_path = None
    config_file = None

    for split in ["val", "train"]:
        p = os.path.join(base_dir, split, scene_full_id, f"{short_id}.basis.glb")
        if os.path.exists(p):
            scene_path = p
            config_file = os.path.join(base_dir, split,
                f"hm3d_annotated_{split}_basis.scene_dataset_config.json")
            break

    if not scene_path:
        raise FileNotFoundError(f"场景未找到: {scene_full_id}")
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config未找到: {config_file}")

    return scene_path, config_file

def build_obj2cls_dict(sim):
    scene = sim.semantic_scene
    obj2cls = {}; cat_name2id = {}; cat_counter = 0
    for obj in scene.objects:
        if obj is None or obj.category is None: continue
        cat_name = obj.category.name("")
        if cat_name not in cat_name2id:
            cat_name2id[cat_name] = cat_counter; cat_counter += 1
        try:
            int_id = int(str(obj.id).split("_")[-1])
        except: continue
        obj2cls[int_id] = (cat_name2id[cat_name], cat_name)
    return obj2cls

def save_frame(sim, agent, output_dir, prefix, idx, all_sem_ids):
    obs = sim.get_sensor_observations()
    state = agent.get_state()
    Image.fromarray(obs["color"][:,:,:3]).save(os.path.join(output_dir, "rgb", f"{prefix}_{idx}.png"))
    np.save(os.path.join(output_dir, "depth", f"{prefix}_{idx}.npy"), obs["depth"])
    sem = obs["semantic"].astype(np.int32)
    np.save(os.path.join(output_dir, "semantic", f"{prefix}_{idx}.npy"), sem)
    all_sem_ids.update(np.unique(sem).tolist())
    pos = state.position; rot = state.rotation
    q = [rot.x, rot.y, rot.z, rot.w]
    with open(os.path.join(output_dir, "pose", f"{prefix}_{idx}.txt"), "w") as f:
        f.write(f"{pos[0]:.6f}\t{pos[1]:.6f}\t{pos[2]:.6f}\t{q[0]:.6f}\t{q[1]:.6f}\t{q[2]:.6f}\t{q[3]:.6f}\n")
    return idx + 1

def main(scene_full_id, output_dir, num_waypoints=80, camera_height=1.5, hfov=90.0, step_size=0.25):
    data_root = os.path.expanduser("~/AAE5303/vlfm/data")
    scene_path, config_file = find_scene_and_config(data_root, scene_full_id)
    prefix = scene_full_id.split('-')[-1]
    print(f"场景: {scene_path}")

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = scene_path
    backend_cfg.scene_dataset_config_file = config_file
    backend_cfg.enable_physics = False

    sensors = []
    for name, stype in [("color", habitat_sim.SensorType.COLOR),
                         ("depth", habitat_sim.SensorType.DEPTH),
                         ("semantic", habitat_sim.SensorType.SEMANTIC)]:
        s = habitat_sim.CameraSensorSpec()
        s.uuid = name; s.sensor_type = stype
        s.resolution = [480, 640]; s.position = [0.0, camera_height, 0.0]; s.hfov = hfov
        sensors.append(s)

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = sensors
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend_cfg, [agent_cfg]))
    print("Simulator 初始化完成。")

    for sub in ["rgb", "depth", "pose", "semantic"]:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    obj2cls = build_obj2cls_dict(sim)
    with open(os.path.join(output_dir, "obj2cls_dict.txt"), "w") as f:
        for oid in sorted(obj2cls.keys()):
            cid, cname = obj2cls[oid]
            f.write(f"{oid}: {cid}, {cname}\n")
    print(f"obj2cls: {len(obj2cls)} 个对象")

    agent = sim.agents[0]
    all_sem_ids = set()
    frame_idx = 0

    # 采样 waypoints 并用贪心 TSP 排序
    raw_pts = [sim.pathfinder.get_random_navigable_point() for _ in range(num_waypoints * 3)]
    # 去重（距离 < 1m 的合并）
    pts = [raw_pts[0]]
    for p in raw_pts[1:]:
        if all(np.linalg.norm(np.array(p) - np.array(q)) > 1.0 for q in pts):
            pts.append(p)
        if len(pts) >= num_waypoints:
            break

    # 贪心 TSP
    ordered = [pts[0]]
    remaining = list(range(1, len(pts)))
    while remaining:
        last = ordered[-1]
        dists = [np.linalg.norm(np.array(last) - np.array(pts[r])) for r in remaining]
        nearest = remaining[np.argmin(dists)]
        ordered.append(pts[nearest])
        remaining.remove(nearest)
    pts = ordered
    print(f"规划了 {len(pts)} 个路径点")

    # 设置起点
    state = agent.get_state()
    state.position = pts[0]
    agent.set_state(state)

    for wp_idx in range(len(pts) - 1):
        start = np.array(agent.get_state().position)
        goal = np.array(pts[wp_idx + 1])

        path = habitat_sim.ShortestPath()
        path.requested_start = start.tolist()
        path.requested_end = goal.tolist()
        if not sim.pathfinder.find_path(path) or len(path.points) < 2:
            continue

        # 沿路径每 step_size 米采一帧
        for pi in range(len(path.points)):
            pt = path.points[pi]
            s = agent.get_state()
            s.position = pt

            # 朝向下一个点
            if pi < len(path.points) - 1:
                fwd = np.array(path.points[pi+1]) - np.array(pt)
                fwd[1] = 0
                if np.linalg.norm(fwd) > 1e-4:
                    yaw = np.arctan2(-fwd[0], -fwd[2])
                    s.rotation = np.quaternion(np.cos(yaw/2), 0, np.sin(yaw/2), 0)
            agent.set_state(s)

            # 拍正前方
            frame_idx = save_frame(sim, agent, output_dir, prefix, frame_idx, all_sem_ids)

            # 每隔 3 个点，额外拍左右各 90 度
            if pi % 3 == 0:
                orig_rot = agent.get_state().rotation
                current_yaw = 2 * np.arctan2(orig_rot.y, orig_rot.w)
                for offset in [np.pi/2, -np.pi/2]:
                    ny = current_yaw + offset
                    s2 = agent.get_state()
                    s2.rotation = np.quaternion(np.cos(ny/2), 0, np.sin(ny/2), 0)
                    agent.set_state(s2)
                    frame_idx = save_frame(sim, agent, output_dir, prefix, frame_idx, all_sem_ids)
                # 恢复
                s3 = agent.get_state()
                s3.rotation = orig_rot
                agent.set_state(s3)

        if (wp_idx+1) % 10 == 0:
            print(f"  路径点 {wp_idx+1}/{len(pts)-1}, 已采集 {frame_idx} 帧")

    sim.close()

    # 补充缺失 semantic id
    missing = all_sem_ids - set(obj2cls.keys())
    if missing:
        with open(os.path.join(output_dir, "obj2cls_dict.txt"), "a") as f:
            for m in sorted(missing):
                f.write(f"{m}: 0, unknown\n")

    print(f"\n✅ 采集完成！共 {frame_idx} 帧，保存在: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_id", type=str, default="00813-svBbv1Pavdk")
    parser.add_argument("--output_dir", type=str, default=os.path.expanduser("~/AAE5303/vlmaps/data/00813-svBbv1Pavdk"))
    parser.add_argument("--num_waypoints", type=int, default=80)
    parser.add_argument("--camera_height", type=float, default=1.5)
    args = parser.parse_args()
    main(args.scene_id, args.output_dir, num_waypoints=args.num_waypoints, camera_height=args.camera_height)
