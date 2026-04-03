import numpy as np, os
import matplotlib.pyplot as plt
import clip, torch

grid = np.load(os.path.expanduser("~/AAE5303/vlmaps/data/00813_svBbv1Pavdk/map/grid_lseg_1.npy"))
weight = np.load(os.path.expanduser("~/AAE5303/vlmaps/data/00813_svBbv1Pavdk/map/weight_lseg_1.npy"))
mask = weight > 0

# 归一化
feat_norm = np.linalg.norm(grid, axis=-1, keepdims=True)
feat_norm[feat_norm < 1e-6] = 1
grid_normed = grid / feat_norm

# 查询词
query = "toilet"
device = "cuda"
clip_model, _ = clip.load("ViT-B/32", device=device)
token = clip.tokenize([query]).to(device)
with torch.no_grad():
    text_feat = clip_model.encode_text(token)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
text_feat = text_feat.cpu().numpy().flatten()

similarity = grid_normed @ text_feat
similarity[~mask] = 0

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：占用图（哪些格子有数据）
axes[0].imshow(mask, cmap="gray", origin="lower")
axes[0].set_title("Occupancy Map")

# 右图：相似度热力图
sim_vis = similarity.copy()
im = axes[1].imshow(sim_vis, cmap="jet", origin="lower", vmin=0)
axes[1].set_title(f"Similarity: '{query}'")
plt.colorbar(im, ax=axes[1])

plt.tight_layout()
plt.savefig(os.path.expanduser("~/AAE5303/vlmaps/map_vis.png"), dpi=150)
print("已保存到 ~/AAE5303/vlmaps/map_vis.png")