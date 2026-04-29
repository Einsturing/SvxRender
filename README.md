# SvxRender

基于 Rust + wgpu 的体素格式渲染预览 Demo（阶段 1：需求与数据结构冻结）。

## 阶段 1 结论

- `.svx` 与 `.svx3` 使用同一解析器入口。
- 当前样本 `basketball.svx3` 可识别为 JSON 结构文件。
- MVP 最小必需字段冻结为：
  - `format`（期望 `svx`）
  - `version`（当前先支持 `3.0`）
  - `dimensions.width/height/depth`（正整数）
  - `voxels[]`（至少包含 `pos: [x, y, z]`）

## SVX/SVX3 最小可用结构（草案）

顶层字段（MVP）：
- `format: string`（required）
- `version: string`（required）
- `dimensions: { width, height, depth, voxel_size? }`（required）
- `voxels: [{ pos, mat?, color? }]`（required）
- `materials`（optional）
- `meta`（optional）
- `statistics`（optional）

样本 `basketball.svx3` 观测值：
- `format=svx`
- `version=3.0`
- `dimensions=33x33x34`
- `voxels=4164`
- `materials` 包含 `mat_0`

## 加载流程（MVP）

1. 读取文件扩展名，仅接受 `.svx` / `.svx3`。
2. 以 UTF-8 文本方式读取文件。
3. 解析 JSON。
4. 校验必需字段：`format`、`version`、`dimensions`、`voxels`。
5. 校验每个 `voxel.pos` 是否在尺寸范围内。
6. 归一化为运行时模型结构，交给后续网格/渲染模块。

## Demo 验收标准（阶段 1）

- 已形成可实现的数据结构草案（见 `src/lib.rs`）。
- 已形成阶段验收清单（见 `docs/acceptance-checklist.md`）。
- 已写明键位与手动验收流程初稿（见下文与验收清单）。
- 已确认 `basketball.svx3` 可被识别。

## 键位草案（后续实现目标）

- 鼠标左键拖拽：旋转
- 鼠标滚轮：缩放
- 鼠标中键拖拽或 `Shift + 左键`：平移
- `R`：重置视角
- `Esc`：退出

## 手动验收流程初稿

1. 启动程序并加载 `basketball.svx3`。
2. 确认控制台/日志显示识别到 `format=svx`、`version=3.0`、`dimensions=33x33x34`、`voxels=4164`。
3. 操作旋转/缩放/平移/重置键位，确认交互响应正确。
4. 保存一张加载 `basketball.svx3` 的截图作为验收证据。

## 当前限制

- 阶段 1 不包含渲染实现，仅冻结规格、流程和验收标准。
- 若后续出现非 JSON 的 SVX 变体（如二进制/压缩），需扩展解析策略。
