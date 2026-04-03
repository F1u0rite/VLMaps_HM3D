import numpy as np
import glob
import os

pose_dir = "/home/fluorite/AAE5303/vlmaps/data/00813_svBbv1Pavdk/pose/"

all_files = sorted(glob.glob(os.path.join(pose_dir, "*.txt")))

xs, zs = [], []
for f in all_files:
    data = np.loadtxt(f)
    xs.append(data[0])
    zs.append(data[2])

origin_x = min(xs)
origin_y = min(zs)

print(f"origin_x = {origin_x:.4f}")
print(f"origin_y = {origin_y:.4f}")
print(f"x 范围: {min(xs):.4f} ~ {max(xs):.4f}")
print(f"z 范围: {min(zs):.4f} ~ {max(zs):.4f}")