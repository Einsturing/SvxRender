# Phase 1 Acceptance Checklist

## 目标
冻结 SVX/SVX3 最小可用字段、加载流程、验收标准，确保 `basketball.svx3` 可被识别。

## 范围
- 同一解析器入口支持 `.svx` 与 `.svx3`
- 阶段 1 不实现渲染，仅定义可执行规格

## 必过项
- [x] 定义最小必需字段：`format`、`version`、`dimensions`、`voxels`
- [x] 定义可选字段：`materials`、`meta`、`statistics`
- [x] 定义统一加载流程（扩展名校验 -> 读取 -> 解析 -> 校验 -> 归一化）
- [x] 定义错误分类（扩展名、JSON、字段缺失、字段类型、越界、版本）
- [x] 定义 demo 验收标准与手动流程
- [x] 定义键位草案

## basketball.svx3 识别基线
- [x] `format == "svx"`
- [x] `version == "3.0"`
- [x] `dimensions == 33 x 33 x 34`
- [x] `voxels.count == 4164`
- [x] `materials` 含 `mat_0`

## 后续测试入口（阶段 2 起）
- [ ] `.svx/.svx3` 扩展名兼容测试
- [ ] 必需字段缺失测试
- [ ] 越界体素坐标测试
- [ ] `basketball.svx3` 解析成功测试
- [ ] 网格面数与顶点范围测试

## 风险与回归点
- 风险：调研报告提及可能存在二进制/压缩 SVX 变体，当前样本为 JSON。
- 回归点：后续实现必须保持 `.svx/.svx3` 单入口，不得拆为两套解析流程。
