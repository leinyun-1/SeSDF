# SeSDF 数据流梳理（结合论文与代码）

本文档基于论文 `SeSDF: Self-evolved Signed Distance Field for Implicit 3D Clothed Human Reconstruction` 与本仓库代码（`single-view/` 与 `multi-view/`），梳理从数据到网络输出的完整数据流，并给出带“数据规模/形状”标注的伪代码。

---

## 1. 总体思路（论文 + 代码对齐）

- 先拟合/读取 **SMPL-X** 网格作为形状先验（数据集中已给出 `mesh_smplx.obj`）。
- 对输入图像提取 **2D 像素对齐特征**（Hourglass 堆叠）。
- 对 SMPL-X 网格提取 **3D 空间对齐特征**（PointNet + 3D-UNet 得到 3D 特征体）。
- 使用 **SeSDF 模块**（MLP）对 **SMPL-X SDF** 进行“自进化”，预测更接近真实衣物的 **SDF + 法向**。
- 将 `2D特征 + 3D特征 + SDF编码 + 法向 (+ 深度特征)` 输入另一个 MLP 得到 **占用概率**。
- 在 3D 空间上评估占用概率，使用 Marching Cubes 重建网格。

> 论文中 3D 特征体是 `128x64x64x64`，而代码里 `LocalPoolPointnet` 的 3D-UNet 输出通道为 `64`（见 `PointNetFilters.py`），因此本实现使用 **64 维 3D 特征**。

---

## 2. 数据预处理（`process_data/`）

1. **PRT 预计算**（与 PIFu 一致）：`process_data/prt_util.py`。
2. **多视角渲染**：`process_data/render_data.py` 生成
   - `RENDER/`：渲染图像
   - `MASK/`：前景掩码
   - `PARAM/`：相机与标定参数
   - `SMPLX/`：`mesh_smplx.obj`

最终训练数据结构（README 里给出）：
```
THU2_processed/
├── UV_RENDER
├── UV_POS
├── UV_NORMAL
├── UV_MASK
├── PARAM
├── MASK
├── GEO/OBJ
├── SMPLX
├── val.txt
```

---

## 3. 关键张量形状（以训练时为准）

记号：
- `B`：batch size
- `V`：视角数（`opt.num_views`）
- `H=W=512`：输入分辨率（`opt.loadSize`）
- `N`：采样点数（`opt.num_sample_inout`，默认 5000）
- `Ns`：表面采样点数（~ `N`）
- `Nv`：SMPL-X 顶点数（论文 10,475；由 `mesh_smplx.obj` 给出）
- `F2D=256`：2D 特征通道
- `F3D=64`：3D 特征通道（代码）
- `Denc=13`：SDF 距离编码维度（`get_embedder(6)` -> 1+2x6）

### 单视图数据（`single-view/lib/data/TrainDataset.py`）
- `img`：`[B, V, 3, H, W]`（训练时 V=1）
- `calib`：`[B, V, 4, 4]`
- `samples`：`[B, 3, N]`（体素内外采样）
- `surface`：`[B, 3, Ns]`（表面采样）
- `normals`：`[B, 3, Ns]`
- `labels`：`[B, 1, N]`（occupancy）
- `sample_sdf`：`[B, 1, N]`（signed distance）
- `smpl`：`[B, V, 1, Nv, 3]` -> 训练时 `squeeze` 后为 `[B, Nv, 3]`
- `smpl_face`：`[B, V, Nf, 3]`
- `smpl_normal`：`[B, V, Nv, 3]`
- `view_id`：`[B, V, 3, 3]`（旋转矩阵）

### 多视图数据（`multi-view/lib/data/TrainDataset.py`）
- 同上，另外有
- `depth_samples`：`[B, V, N]`（每视角射线与 SMPL 交点深度）
- `depth_surface`：`[B, V, Ns]`

---

## 4. 模型内部数据流

### 4.1 2D 特征（Hourglass）
- 输入图像 `I` -> `HGFilter` -> `im_feat_list`（堆叠 Hourglass 输出）
- 对每个 3D 点，使用投影坐标 `(x, y)` 在 2D 特征图上做双线性采样：
  - `F2D(X)` in `R^{256}`

### 4.2 3D 特征（PointNet + 3D-UNet）
- SMPL-X 顶点规范化到 `[0,1]^3`
- PointNet 提取点特征并聚合成稀疏 3D 网格
- 3D-UNet 输出 `ES(S)` in `R^{64x64x64x64}`
- 对每个 3D 点在 3D 特征体上做三线性采样：
  - `F3D(X)` in `R^{64}`

### 4.3 SeSDF 模块（SDF 自进化）
- 从 SMPL-X 网格计算 **初始 SDF** 与 **法向**：`d'(X), n'(X)`
- 对 `d'(X)` 做距离编码（NeRF 式高频编码）
- 输入：`F2D(X), F3D(X), D(d'(X)), n'(X) (+ z_feat)`
- 输出：`d(X)` in `R` 和 `n(X)` in `R^3`

### 4.4 Occupancy MLP
- 将 `d(X)` 再编码，与 `F2D/F3D/normal` 拼接，输出 `O(X)`

### 4.5 多视图特有：遮挡感知特征融合
- 在每个视角计算 `vis_depth = 1 / |z - depth|`
- 用 `feat_select` 对视角特征加权平均（近深度视角权重大）
- 融合后的特征进入 SeSDF / Occupancy MLP

### 4.6 论文中的多视图自标定（代码未显式实现）
论文提出在 **无标定多视图** 场景下的自标定流程：
- 先对每张图像独立拟合 SMPL-X。
- 取多视角拟合得到的形状/姿态/表情参数的平均值，作为共享 SMPL-X 的初始化。
- 共同优化共享 SMPL-X 与每个视角的全局旋转，使投影轮廓与人体 mask 的 IoU 最大化，同时最小化 2D 关键点误差。
- 得到的视角旋转即相机外参，可用于把 3D 点从模型坐标系变换到各视角坐标系。

本仓库训练使用 THUman 预处理数据，视角/标定由渲染阶段给出，因此代码中没有显式的自标定优化步骤。

---

## 5. 伪代码（含数据规模）

### 5.1 单视图训练主流程（对应 `single-view/apps/train_shape.py`）

```text
# 常量/超参
B = batch_size
V = num_views (单视图时 V=1)
H = W = 512
N = num_sample_inout (默认 5000)
Ns = num_sample_inout
Nv = SMPL-X 顶点数
F2D = 256, F3D = 64, Denc = 13

# 输入
img           : [B, V, 3, H, W]
calib         : [B, V, 4, 4]
samples       : [B, 3, N]
surface       : [B, 3, Ns]
labels_occ    : [B, 1, N]
labels_sdf    : [B, 1, N]
labels_normal : [B, 3, Ns]
smpl_v        : [B, Nv, 3]
smpl_f        : [B, Nf, 3]
smpl_n        : [B, Nv, 3]
view_id       : [B, V, 3, 3]

# 1) reshape / flatten view
img   -> [B*V, 3, H, W]
calib -> [B*V, 4, 4]
if V>1:
  samples -> repeat to [B*V, 3, N]
  surface -> repeat to [B*V, 3, Ns]

# 2) 2D 特征 (HGFilter)
im_feat_list = HGFilter(img)
# 每个 stack: [B*V, 256, 128, 128]

# 3) 3D 特征 (PointNet + 3D-UNet)
# smpl_v 归一化 -> smpl_v_norm: [B, Nv, 3] in [0,1]
smpl_feats = LocalPoolPointnet(smpl_v_norm)
# smpl_feats: [B, 64, 64, 64, 64]

# 4) 对 samples / surface 执行 query
for each im_feat in im_feat_list:
  # 4.1 投影到图像平面
  xyz = orthogonal(samples, calib)        # [B*V, 3, N]
  xy  = xyz[:, :2, :]                     # [B*V, 2, N]
  z   = xyz[:, 2:3, :]                    # [B*V, 1, N]
  z_feat = DepthNormalizer(z)             # [B*V, 1, N]

  # 4.2 2D 特征采样
  F2D = grid_sample(im_feat, xy)          # [B*V, 256, N]

  # 4.3 3D 特征采样
  points_norm = normalize_3d(samples)     # [B*V, 3, N] in [0,1]
  F3D = grid_sample_3d(smpl_feats, points_norm)
  # F3D: [B*V, 64, N]

  # 4.4 计算 SMPL-X SDF 与法向
  d_prime, n_prime = cal_sdf(smpl_v, smpl_f, smpl_n, samples)
  # d_prime: [B*V, 1, N], n_prime: [B*V, 3, N]
  D_dprime = embedder(d_prime)            # [B*V, 13, N]

  # 4.5 SeSDF 模块 (SDF + normal)
  sdf_in = concat(F2D, z_feat, F3D, D_dprime, n_prime)
  # sdf_in: [B*V, 256+1+64+13+3, N]
  sdf_out = MLP_sdf(sdf_in)               # [B*V, 4, N]
  d = sdf_out[:, 0:1, :]                  # [B*V, 1, N]
  n = sdf_out[:, 1:4, :]                  # [B*V, 3, N]

  # 4.6 Occupancy MLP
  D_d = embedder(d)                       # [B*V, 13, N]
  occ_in = concat(F2D, z_feat, F3D, D_d, n)
  occ = MLP_occ(occ_in)                   # [B*V, 1, N]

# 5) loss
loss = 0.15 * |d(surface)|
     + 0.15 * (d(samples) - labels_sdf)
     + 0.10 * ||n(surface) - labels_normal||
     + 1.00 * MSE(occ, labels_occ)
     + 0.10 * (||grad(d)|| - 1)^2
```

### 5.2 多视图训练主流程（对应 `multi-view/`）

```text
# 输入 (与单视图相同，但 V>1)
img            : [B, V, 3, H, W]
calib          : [B, V, 4, 4]
samples        : [B, 3, N]
surface        : [B, 3, Ns]
smpl_v         : [B, V, 1, Nv, 3]
smpl_f         : [B, V, Nf, 3]
smpl_n         : [B, V, Nv, 3]
view_id        : [B, V, 3, 3]
depth_samples  : [B, V, N]
depth_surface  : [B, V, Ns]

# 1) flatten view
img   -> [B*V, 3, H, W]
calib -> [B*V, 4, 4]
smpl_v -> [B*V, Nv, 3]
if V>1:
  samples -> repeat to [B*V, 3, N]
  surface -> repeat to [B*V, 3, Ns]

# 2) 2D/3D 特征提取与采样（同单视图，但无 z_feat）
F2D: [B*V, 256, N]
F3D: [B*V, 64, N]
D_dprime: [B*V, 13, N]

# 3) 计算可见性权重 (occlusion-aware)
vis_depth = 1 / |z - depth|               # [B*V, 1, N]
# 将 (B*V) 维度看成 V 个视角，做加权融合
feat_fused = feat_select(feat, vis_depth) # [1, C, N]

# 4) 用融合后的特征做 SeSDF 与 occupancy 预测
sdf_out = MLP_sdf(feat_fused)
occ_out = MLP_occ(feat_fused)

# 5) loss 与单视图一致
```

### 5.3 推理 / 重建（`mesh_util.reconstruction`）

```text
# 在边界框内建立 3D 网格
coords: [R^3, 3]

# 对每个网格点调用 net.query 得到 occupancy
occ = net.query(coords)

# Marching Cubes
mesh = marching_cubes(occ, threshold=0.5)
```

---

## 6. 论文与代码的关键对应关系

| 论文模块 | 代码位置 | 说明 |
|---|---|---|
| 2D Hourglass | `HGFilters.py` | 输出 256 通道特征图（约 128x128） |
| 3D 特征体 | `PointNetFilters.py` + `unet3d.py` | 输出 64 通道 3D 特征体 |
| SeSDF 模块 | `HGPIFuNet.py` + `SurfaceClassifier` | `surface_classifier_sdf` 输出 SDF + Normal |
| Distance Encoding | `embedder.py` | multires=6 -> 13 维编码 |
| Occlusion-aware fusion | `multi-view/lib/mesh_util.py::feat_select` | `vis_depth` 权重平均 |
| SMPL-X SDF 计算 | `mesh_util.py::cal_sdf` | 点到三角形距离 + inside/outside |

---

## 7. 数据流总结（一句话版）

**输入图像 -> 2D 特征 + SMPL-X -> 3D 特征 + 初始 SDF -> SeSDF 自进化 -> occupancy -> Marching Cubes -> 重建网格**，多视图情况下用 SMPL-X 估计视角并用深度权重融合特征。
