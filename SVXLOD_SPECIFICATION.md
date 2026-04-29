# SVXLOD 规范

## 概述

**SVXLOD (Semantic Voxel LOD)** 是一种基于 **SVX3** 构建的**多级细节 (LOD) 体素格式**。它将稀疏体素表示预计算为分辨率逐层减半的金字塔，支持从同一文件中即时提取任意 LOD 级别的标准 SVX3 数据。

## 设计目标

- **单一文件多 LOD**：一个文件同时存储从精细到粗糙的多个体素层级
- **即时提取**：无需重新采样，可直接解码出指定 LOD 的完整 SVX3
- **紧凑存储**：每级使用 Delta-RLE + 材质 RLE + gzip 压缩
- **规范网格对齐**：所有 LOD 对齐到 `2^n` 分辨率，便于 GPU/八叉树加速

---

## LOD 级别定义

给定原始 SVX3 的维度 `(width, height, depth)`：

```
max_lod = ceil(log2(max(width, height, depth)))
```

LOD 级别 `n`（`0 <= n <= max_lod`）对应的属性：

| 属性 | 公式 |
|------|------|
| 规范网格分辨率 | `2^n` |
| 体素尺寸 | `original_voxel_size * 2^(max_lod - n)` |
| 实际维度 | `ceil(width / scale) × ceil(height / scale) × ceil(depth / scale)` |
| 缩放因子 | `scale = 2^(max_lod - n)` |

> **示例**：`joy_0008.svx3` 尺寸为 `120×38×222`，`max_lod = 8`（因为 `2^8 = 256 >= 222`）
> - LOD 8: `120×38×222` @ `0.008m`
> - LOD 7: `60×19×111` @ `0.016m`
> - LOD 6: `30×10×56` @ `0.032m`
> - LOD 0: `1×1×1` @ `2.048m`

---

## 格式结构

```json
{
  "format": "svxlod",
  "version": "1.0",
  "meta": {
    "name": "joy_0008",
    "source": "gltf_to_svx3"
  },
  "bounds": {
    "min": [-0.473, -0.113, 0.0009],
    "max": [0.473, 0.175, 1.763]
  },
  "max_lod": 8,
  "n_materials": 15,
  "palette": {
    "0": { "a": [0.8, 0.1, 0.1], "r": 0.5, "m": 0.0 },
    "1": { "a": [0.019, 0.014, 0.012], "r": 0.5, "m": 0.0 }
  },
  "statistics": {
    "total_voxels": 36510,
    "n_levels": 8
  },
  "levels": [
    {
      "lod": 8,
      "voxel_size": 0.008,
      "dimensions": { "width": 120, "height": 38, "depth": 222 },
      "n_voxels": 36510,
      "positions": "H4sIAAAAAAAA...",
      "materials": "H4sIAAAAAAAA...",
      "sdf": "H4sIAAAAAAAA...",
      "normals": "H4sIAAAAAAAA..."
    },
    {
      "lod": 7,
      "voxel_size": 0.016,
      "dimensions": { "width": 60, "height": 19, "depth": 111 },
      "n_voxels": 8924,
      "positions": "H4sIAAAAAAAA...",
      "materials": "H4sIAAAAAAAA...",
      "sdf": "H4sIAAAAAAAA...",
      "normals": "H4sIAAAAAAAA..."
    }
  ]
}
```

---

## 字段说明

### 顶层字段

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `format` | string | ✅ | 固定为 `"svxlod"` |
| `version` | string | ✅ | 版本号，如 `"1.0"` |
| `meta` | object | ❌ | 元信息（继承自源 SVX3） |
| `meta.name` | string | ❌ | 模型名称 |
| `meta.source` | string | ❌ | 来源标识，如 `"gltf_to_svx3"` |
| `bounds` | object | ✅ | 模型在世界空间中的 AABB |
| `bounds.min` | array[3] | ✅ | 最小边界 `[x, y, z]`（米）|
| `bounds.max` | array[3] | ✅ | 最大边界 `[x, y, z]`（米）|
| `max_lod` | int | ✅ | 最大 LOD 级别，`ceil(log2(max_dim))` |
| `n_materials` | int | ✅ | 材质调色板数量 |
| `palette` | object | ✅ | 紧凑材质调色板，键为 `"0"`, `"1"` 等索引字符串 |
| `statistics` | object | ✅ | 顶层统计信息（自描述元数据） |
| `statistics.total_voxels` | int | ✅ | 最高 LOD 级别的体素总数（原始精度） |
| `statistics.n_levels` | int | ✅ | 实际存储的 LOD 层级数量 |
| `levels` | array | ✅ | LOD 级别数组，从高分辨率到低分辨率排列 |

### 材质调色板 (palette)

| 属性 | 类型 | 描述 |
|------|------|------|
| `a` | array[3] | Albedo (RGB)，范围 `[0, 1]` |
| `r` | float | Roughness，范围 `[0, 1]` |
| `m` | float | Metallic，范围 `[0, 1]` |

> 提取为 SVX3 时，索引 `i` 对应材质名 `mat_i`。

### LOD 级别 (level)

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `lod` | int | ✅ | LOD 级别编号 |
| `voxel_size` | float | ✅ | 当前 LOD 的体素物理尺寸（米）|
| `dimensions` | object | ✅ | 当前 LOD 的实际体素网格尺寸 |
| `n_voxels` | int | ✅ | 当前 LOD 的体素总数 |
| `positions` | string | ✅ | Base64(gzip(Delta-RLE 编码的位置数据)) |
| `materials` | string | ✅ | Base64(gzip(RLE 编码的材质索引)) |
| `sdf` | string | ❌ | Base64(gzip(float32 数组))，SDF 值 |
| `normals` | string | ❌ | Base64(gzip(float32 数组))，法线 `[nx, ny, nz]` |

---

## 编码细节

### 1. Positions - Delta-RLE 编码

体素位置按 **Z-order（字典序 `z, y, x`）** 排序后编码。

**字节格式**：
```
[count: uint8][dx: int32 LE][dy: int32 LE][dz: int32 LE]
```

- **首条记录**：`count` 为重复次数，`dx, dy, dz` 为绝对坐标
- **后续记录**：`dx, dy, dz` 为与前一个位置的差分，相同差分最多连续 `255` 次

**解码算法**：
```python
prev = None
while data:
    cnt = read_uint8()
    dx, dy, dz = read_int32_le(), read_int32_le(), read_int32_le()
    if prev is None:
        pos = (dx, dy, dz)
        repeat cnt times: output pos
    else:
        repeat cnt times:
            pos = (prev.x + dx, prev.y + dy, prev.z + dz)
            output pos
            prev = pos
```

### 2. Materials - 简单 RLE 编码

材质索引为 `uint8` 数组，使用简单行程长度编码：

**字节格式**：
```
[value: uint8][count: uint8]
```

- 每条记录 2 字节
- 相同材质最多连续 `255` 次

### 3. SDF & Normals

- `sdf`：`n_voxels` 个 `float32` 的扁平数组，gzip 压缩后 Base64
- `normals`：`n_voxels × 3` 个 `float32` 的扁平数组，gzip 压缩后 Base64

---

## LOD 生成规则

从 LOD `n` 降采样到 LOD `n-1` 时，每 `2×2×2` 个体素块合并为 1 个父体素：

| 属性 | 合并规则 |
|------|----------|
| 位置 | `floor(pos / 2)` |
| 材质 | 块内材质的**众数**（出现次数最多）|
| SDF | 块内所有 SDF 的**平均值** |
| 法线 | 块内所有法线的**平均值**，然后归一化 |

---

## SVX3 提取规则

从 SVXLOD 提取指定 LOD `n` 为 SVX3 标准版时：

1. 解码 `positions` 和 `materials`
2. 将 `palette` 索引 `i` 映射为材质名 `mat_i`
3. 可选解码 `sdf` 和 `normals`
4. 组装为 SVX3 的 `voxels` 数组
5. 使用 `svxlod.bounds` 和 `level.dimensions` / `level.voxel_size` 填充 `dimensions` 字段

---

## 压缩性能（示例）

基于 `joy_0008.svx3`（36,510 表面体素）：

| 格式 | 文件大小 | 说明 |
|------|---------|------|
| SVX3 (原始 JSON) | ~5.2 MB | 纯文本，含 36K 体素完整记录 |
| SVXLOD (LOD 8~5) | ~388 KB | 4 级 LOD + Delta-RLE + gzip |
| SVXLOD (仅 LOD 8) | ~120 KB | 单级最优压缩 |

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2026-04 | 初始版本，支持 Delta-RLE + 材质 RLE + gzip |

---

## 参考实现

- Python: `svxlod.py` — 构建与提取工具
