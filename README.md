# SvxRender

Rust + wgpu 实时体素模型查看器，支持 SVX3 / SVXLOD 格式的解析、体素化与 GPU 渲染。

## 功能概览

- **多格式解析** — 统一入口加载 `.svx` / `.svx3` / `.svxlod`，归一化为同一运行时模型
- **双渲染后端**
  - **RT 光线追踪**（默认）— GPU Compute Shader 实现 DDA 体素遍历 + SDF 球面追踪，GGX BRDF、AO、点光源阴影、TAA、色调映射、地面平面
  - **Raster 光栅化** — 传统可见面网格 + 方向光照三角面渲染
- **体素体积构建** — 占据网格、RGBA 颜色、SDF、材质参数纹理
- **Macro-Occupancy 加速** — 粗粒度 Brick 网格跳过空区域，加速光线遍历
- **LOD 下采样** — 自动降采样生成低精度体积（颜色平均、SDF 取最近面）
- **轨道相机** — 旋转 / 平移 / 缩放 / 重置，兼容 MagicaVoxel 视角
- **截图导出** — 按 `P` 或 `F12` 保存当前帧为 PNG

## 项目结构

```
SvxRender/
├── src/
│   ├── main.rs              # 入口：CLI 参数解析 + winit 事件循环
│   ├── app.rs               # 应用主循环：解析、相机、渲染器协调
│   ├── camera.rs            # OrbitCamera（轨道相机）
│   ├── input.rs             # 输入控制器（键鼠映射）
│   ├── svx/
│   │   ├── types.rs         # SvxModel / Voxel / Dimensions / MaterialDef 等数据类型
│   │   └── parser.rs        # SVX3 JSON 解析 + SVXLOD base64/gzip 解码
│   ├── volume/
│   │   ├── grid.rs          # OccupancyGrid（占据网格）
│   │   ├── sdf.rs           # SignedDistanceField（有符号距离场）
│   │   └── dense_volume.rs  # DenseVoxelVolume + MacroOccupancyGrid + LOD 下采样
│   ├── mesh/
│   │   └── voxel_mesher.rs  # 可见面网格生成（相邻体素面剔除）
│   └── render/
│       ├── mod.rs            # Renderer 统一分发
│       ├── pipeline.rs       # Raster 后端（顶点/片元着色器）
│       └── rt_pipeline.rs    # RT 后端（Compute Shader 光线追踪）
├── tests/                    # 集成测试（解析、体积、网格、SDF、格式对等）
├── tools/
│   └── compare_screenshots/  # A/B 截图对比脚本（MSE / PSNR / Sobel / 直方图）
├── docs/
│   ├── acceptance-checklist.md
│   ├── visual-baseline.md
│   └── visual-baseline/cases/
├── SVX3_SPECIFICATION.md     # SVX3 语义体素格式规范
├── SVXLOD_SPECIFICATION.md   # SVXLOD 多细节层次格式规范
└── roadmap.md                # 开发路线图
```

## 构建与运行

```bash
# 构建
cargo build --release

# 默认以 RT 后端加载 basketball.svxlod
cargo run --release

# 指定模型和后端
cargo run --release -- --backend rt path/to/model.svxlod
cargo run --release -- --backend raster path/to/model.svx3
```

> 模型文件需放置在 `assets/models/` 目录下（已加入 `.gitignore`，不随仓库分发）。

## 键位

| 操作 | 按键 |
|------|------|
| 旋转 | 鼠标左键拖拽 |
| 平移 | 鼠标中键拖拽 / Shift + 左键拖拽 |
| 缩放 | 鼠标滚轮 |
| 重置视角 | `R` |
| 截图 | `P` / `F12` |
| 退出 | `Esc` |

## 依赖

| 库 | 用途 |
|----|------|
| wgpu 0.19 | GPU 抽象（Vulkan / Metal / DX12 / WebGPU） |
| winit 0.29 | 跨平台窗口与事件循环 |
| glam 0.27 | 线性代数（Vec3 / Mat4 / 投影） |
| serde + serde_json | JSON 解析 |
| flate2 | gzip 解压（SVXLOD） |
| base64 | Base64 解码（SVXLOD） |
| png | PNG 截图编码 |

## 支持的文件格式

### SVX3（`.svx` / `.svx3`）

JSON 文本格式，直接描述体素数据。必需字段：`format`、`version`、`dimensions`、`voxels`。支持逐体素颜色、SDF、PBR 材质。

### SVXLOD（`.svxlod`）

多细节层次格式，基于 SVX3。体素数据以 base64 + gzip 压缩的二进制形式存储，位置使用 Delta-RLE 编码。相比等价 SVX3 大幅缩小（例：basketball 94 MB SVX3 → 2.4 MB SVXLOD）。

## 测试

```bash
cargo test
```

集成测试覆盖：SVX3 / SVXLOD 解析、格式对等性、体素体积构建、网格生成、SDF 计算。

## 许可

私有项目，未公开授权。
