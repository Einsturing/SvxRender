clevr/SVX3_SPECIFICATION.md
```

```markdown
# SVX3 语义体素格式规范

## 概述

SVX3 (Semantic Voxel Format v3) 是一种用于存储 3D 语义体素数据的文件格式，专为机器学习训练和 3D 可视化设计。

## 设计目标

- **紧凑存储**: 支持高效压缩，减少存储空间和传输带宽
- **语义丰富**: 支持 SDF、材质（PBR）、法线等多种属性
- **工具兼容**: 易于解析和生成，可与常用 3D 工具集成
- **可扩展**: 支持多种变体（标准版、Ultra版）

## 目录

1. [标准版 (SVX3)](#标准版-svx3)
2. [Ultra版 (SVX3u)](#ultra版-svx3u)
3. [数据类型定义](#数据类型定义)
4. [通道映射](#通道映射)
5. [示例](#示例)

---

## 标准版 SVX3

### 格式结构

```json
{
  "format": "svx",
  "version": "3.0",
  "meta": {
    "name": "model_name",
    "description": "Optional description",
    "created": "2024-01-01T00:00:00Z",
    "source": "torch_to_svx3",
    "original_shape": [10, 64, 64, 64]
  },
  "dimensions": {
    "width": 64,
    "height": 64,
    "depth": 64,
    "voxel_size": 0.05
  },
  "statistics": {
    "total_voxels": 105759,
    "visible_voxels": 50733,
    "material_count": 3,
    "sdf_compressed": true,
    "sdf_resolution": [64, 64, 64]
  },
  "materials": {
    "mat_0": {
      "albedo": [0.7, 0.7, 0.8],
      "roughness": 0.2,
      "metallic": 1.0
    },
    "mat_1": {
      "albedo": [0.9, 0.3, 0.1],
      "roughness": 0.5,
      "metallic": 0.0
    }
  },
  "voxels": [
    {
      "pos": [32, 32, 32],
      "mat": "mat_0",
      "sdf": -0.5,
      "normal": [0.0, 1.0, 0.0]
    }
  ],
  "sdf": {
    "resolution": [64, 64, 64],
    "voxel_size": 0.05,
    "encoding": {
      "type": "uint8",
      "range": [-1, 1]
    },
    "data": "<base64 gzip compressed>"
  }
}
```

### 字段说明

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `format` | string | ✅ | 格式标识符，值: `"svx"` |
| `version` | string | ✅ | 版本号，值: `"3.0"` |
| `meta` | object | ❌ | 元数据信息 |
| `meta.name` | string | ❌ | 模型名称 |
| `meta.description` | string | ❌ | 描述信息 |
| `meta.created` | string | ❌ | 创建时间 ISO 8601 |
| `meta.source` | string | ❌ | 来源标识 |
| `dimensions` | object | ✅ | 维度信息 |
| `dimensions.width` | int | ✅ | X 方向体素数 |
| `dimensions.height` | int | ✅ | Y 方向体素数 |
| `dimensions.depth` | int | ✅ | Z 方向体素数 |
| `dimensions.voxel_size` | float | ❌ | 每个体素的物理尺寸（米） |

> **坐标系说明**：`width` / `height` / `depth` 仅表示体素数组在 **X / Y / Z** 三个轴上的尺寸，是轴维度的别名。它们不特指空间中的"垂直高度"或"前后深度"。具体的空间朝向取决于模型所采用的坐标系约定（如 Z-up 或 Y-up）。`pos` 中的 `[x, y, z]` 必须与这三个维度按同一顺序对应。
| `statistics` | object | ❌ | 统计信息 |
| `materials` | object | ✅ | 材质定义 |
| `voxels` | array | ✅ | 体素列表 |
| `sdf` | object | ❌ | 压缩的SDF网格 |

#### 材质定义

材质对象键为材质名称（`mat_0`, `mat_1` 等），值为材质属性：

| 属性 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `albedo` | array[3] | [0.5,0.5,0.5] | RGB 颜色 [0, 1] |
| `roughness` | float | 0.5 | 粗糙度 [0, 1] |
| `metallic` | float | 0.0 | 金属度 [0, 1] |
| `emissive` | array[3] | null | 自发光 RGB |
| `opacity` | float | 1.0 | 不透明度 [0, 1] |

#### 体素定义

| 属性 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `pos` | array[3] | ✅ | 位置 [x, y, z] |
| `mat` | string | ✅ | 材质引用 (`mat_0` 等) |
| `sdf` | float | ❌ | SDF 值 [-1, 1] |
| `normal` | array[3] | ❌ | 法线 [nx, ny, nz] |

#### SDF 网格

| 属性 | 类型 | 描述 |
|------|------|------|
| `resolution` | array[3] | SDF 网格分辨率 |
| `voxel_size` | float | 物理尺寸 |
| `encoding.type` | string | `"uint8"` 或 `"float16"` |
| `encoding.range` | array[2] | 值范围，如 `[-1, 1]` |
| `data` | string | Base64 编码的数据 |

---

## Ultra版 SVX3u

### 设计理念

Ultra版通过二进制编码和压缩实现极致压缩率：
- **Delta-RLE 编码位置**: 体素位置差分 + 行程长度编码
- **材质索引 RLE**: 连续相同材质合并存储
- **可选 SDF**: 可从二值占用通过 EDT 重构

### 格式结构

```json
{
  "format": "svx3u",
  "version": "1.0",
  "meta": {
    "name": "model_name",
    "description": "",
    "voxel_size": 0.05
  },
  "dimensions": {
    "width": 64,
    "height": 64,
    "depth": 64
  },
  "bounds": {
    "min": [0, 0, 0],
    "max": [63, 63, 63]
  },
  "n_voxels": 50733,
  "n_materials": 3,
  "palette": {
    "0": {
      "r": 0.2,
      "m": 1.0,
      "a": [0.7, 0.7, 0.8]
    },
    "1": {
      "r": 0.5,
      "m": 0.0,
      "a": [0.9, 0.3, 0.1]
    }
  },
  "data": {
    "positions": "<base64 delta+RLE>",
    "materials": "<base64 RLE uint8>"
  }
}
```

### 字段说明

| 字段 | 类型 | 描述 |
|------|------|------|
| `format` | string | 格式标识符，值: `"svx3u"` |
| `version` | string | 版本号 |
| `dimensions` | object | 网格维度 |
| `n_voxels` | int | 体素数量 |
| `n_materials` | int | 材质数量 |
| `palette` | object | 材质调色板 |
| `data.positions` | string | 位置数据 (Base64) |
| `data.materials` | string | 材质索引 (Base64) |

#### 位置编码 (Delta-RLE)

位置数据使用 **Delta-RLE** 编码：

```
原始位置: [(32,32,32), (32,32,33), (32,32,34), ...]
Delta编码: [(32,32,32), (0,0,1), (0,0,1), ...]
RLE压缩:  [(32,32,32), 3×(0,0,1), ...]
字节格式: [count, x, y, z, count, x, y, z, ...]
```

每条记录 5 字节：
- `count` (1 byte): 重复次数 (0-255)
- `x, y, z` (4 bytes each, little-endian int32): 差分值

#### 材质索引编码 (RLE)

材质索引使用简单 RLE：

```
格式: [value, count, value, count, ...]
每条 2 字节
```

---

## 数据类型定义

### 颜色 (Albedo)

```typescript
type Color = [number, number, number];  // RGB, 范围 [0, 1]
```

### 位置

```typescript
type Position = [number, number, number];  // [x, y, z], 整数体素坐标
```

### 法线

```typescript
type Normal = [number, number, number];  // 单位向量, 范围 [-1, 1]
```

### SDF 值

```typescript
type SDF = number;  // 范围 [-1, 1], -1=内部, 0=表面, 1=外部
```

### 材质

```typescript
interface Material {
  albedo: Color;      // RGB 基色
  roughness: number;  // [0, 1], 0=光滑, 1=粗糙
  metallic: number;   // [0, 1], 0=非金属, 1=金属
  emissive?: Color;   // 自发光 (可选)
  opacity?: number;   // [0, 1] (可选)
}
```

### 体素

```typescript
interface Voxel {
  position: Position;
  material: string;   // 材质引用键
  sdf?: SDF;          // SDF 值 (可选)
  normal?: Normal;    // 法线 (可选)
}
```

---

## 通道映射

### PyTorch Tensor [10, N, N, N]

| 通道 | 内容 | 数据类型 | 范围 |
|------|------|----------|------|
| [0] | SDF | float16 | [-1, 1] |
| [1] | Gradient X | float16 | [-1, 1] |
| [2] | Gradient Y | float16 | [-1, 1] |
| [3] | Gradient Z | float16 | [-1, 1] |
| [4] | Albedo R | float32 | [0, 1] |
| [5] | Albedo G | float32 | [0, 1] |
| [6] | Albedo B | float32 | [0, 1] |
| [7] | Roughness | float16 | [0, 1] |
| [8] | Metallic | float16 | [0, 1] |
| [9] | Mask | float32 | {0, 1} |

---

## 示例

### 最小示例 (Standard)

```json
{
  "format": "svx",
  "version": "3.0",
  "dimensions": {
    "width": 8,
    "height": 8,
    "depth": 8
  },
  "materials": {
    "mat_0": {"albedo": [0.7, 0.7, 0.8]}
  },
  "voxels": [
    {"pos": [4, 4, 4], "mat": "mat_0"}
  ]
}
```

### 完整示例 (Standard with SDF)

```json
{
  "format": "svx",
  "version": "3.0",
  "dimensions": {
    "width": 64,
    "height": 64,
    "depth": 64,
    "voxel_size": 0.05
  },
  "materials": {
    "mat_0": {
      "albedo": [0.8, 0.3, 0.1],
      "roughness": 0.3,
      "metallic": 0.9
    }
  },
  "voxels": [
    {
      "pos": [32, 32, 32],
      "mat": "mat_0",
      "sdf": -0.5,
      "normal": [0.0, 1.0, 0.0]
    }
  ],
  "sdf": {
    "resolution": [64, 64, 64],
    "encoding": {"type": "float16", "range": [-1, 1]},
    "data": "H4sIAAAAAAAA/..."
  }
}
```

### Ultra版最小示例

```json
{
  "format": "svx3u",
  "version": "1.0",
  "dimensions": {"width": 64, "height": 64, "depth": 64},
  "n_voxels": 1000,
  "n_materials": 2,
  "palette": {
    "0": {"a": [0.7, 0.7, 0.8], "r": 0.2, "m": 1.0},
    "1": {"a": [0.9, 0.3, 0.1], "r": 0.3, "m": 0.0}
  },
  "data": {
    "positions": "AQAAAAIAAAADAAAAAQAAAA==",
    "materials": "AQAAAA=="
  }
}
```

---

## 压缩性能对比

| 格式 | 64³ 球体 (105K 占用) | 压缩率 |
|------|---------------------|--------|
| 原始 Tensor [10,64³] float16 | 10.5 MB | 1x |
| Standard SVX3 (JSON) | ~5 MB | ~2x |
| Standard SVX3 + gzip | ~500 KB | ~20x |
| **Ultra SVX3u** | **~50 KB** | **~200x** |
| Ultra SVX3u + gzip | **~7 KB** | **~1500x** |

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2024-01 | 初始标准版 |
| 2.0 | 2024-02 | 添加 SDF 网格、PBR 材质 |
| 3.0 | 2024-03 | 重构格式，添加统计信息 |
| 3.0u (Ultra) | 2024-03 | 二进制编码，超高压缩率 |

---

## 参考实现

- Python: `torch_to_svx3.py` (标准版)
- Python: `torch_to_svx3_ultra.py` (Ultra版)
- Python: `svx3_to_tensor.py` (导入器)

---

## 许可证

MIT License