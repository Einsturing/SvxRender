**目标**：保持 `SDF + 体素光追` 路线，把观感做到“肉眼非常接近 MagicaVoxel”。

**阶段计划（低风险到高收益）**

1. **Phase A：建立可比基线（1-2天）**
- 内容：
  - 固定同机位、同模型、同分辨率的 A/B 截图流程（Magicavoxel vs RT）。
  - 加入图像指标：亮度直方图、均方误差、边缘对比度（仅做辅助）。
- 改动：
  - `docs/visual-baseline.md`
  - `tools/compare_screenshots/*`（可选脚本）
- 验收：
  - 每次改动都能输出同视角对比图和误差数字。

2. **Phase B：数据保真（vox→svx3）对齐（2-4天）**
- 内容：
  - 完整映射 `.vox` 的 palette 与 `MATL` 参数到 `svx3`（至少：albedo/spec/rough/metal/emissive/ior）。
  - 校验每体素颜色与材质索引一致。
- 改动：
  - `src/svx/parser.rs`、`src/svx/types.rs`
  - 转换工具相关文件（若在仓库内）
  - `tests/vox_svxlod_parity.rs`（新增）
- 验收：
  - 同模型材质字段无缺失；颜色抽样一致率接近 100%。

3. **Phase C：SDF 质量升级（2-3天）**
- 内容：
  - 高质量 SDF 采样（已做三线性）继续加：梯度预滤波、法线稳定化。
  - hit refinement 自适应步数（静止更高，运动更低）。
- 改动：
  - `src/render/rt_pipeline.rs`
- 验收：
  - 轮廓锯齿和法线噪声明显下降，静止图不闪。

4. **Phase D：光照模型接近 MV（4-6天）**
- 内容：
  - 主光 + 天空环境 + 地面反照 + 接触阴影分层。
  - BRDF 升级（GGX + Fresnel + energy conservation），支持材质参数。
  - 软阴影由“单核抖动”升级为“多锥/多样本可控”。
- 改动：
  - `src/render/rt_pipeline.rs`
  - 材质 uniform/纹理绑定结构
- 验收：
  - 对比图中“深蓝高光、暗部层次、投影扎实感”接近 MV。

5. **Phase E：一跳间接光（GI-lite）（4-8天）**
- 内容：
  - 保持实时前提下做 1-bounce GI（低样本 + 时域累积）。
  - 对 emissive 做有限传播（可选）。
- 改动：
  - `src/render/rt_pipeline.rs`（新增 GI pass/分支）
- 验收：
  - 内角、背光区域不再“死黑/死灰”，接近 MV 的体积感。

6. **Phase F：时域稳定与降噪（3-5天）**
- 内容：
  - TAA 升级：运动自适应权重、历史置信度、clamp 分区。
  - 可选 bilateral/ATrous 一轮降噪。
- 改动：
  - `src/render/rt_pipeline.rs`
- 验收：
  - 相机静止时快速收敛；移动时 ghosting 可控。

7. **Phase G：色彩与后期标定（2-3天）**
- 内容：
  - ACES/Filmic 曲线标定、曝光自动/手动模式、饱和对比可控。
  - 输出链路确保 linear->display 一致。
- 改动：
  - `src/render/rt_pipeline.rs`
  - `README.md`（参数说明）
- 验收：
  - 色调肉眼接近 MV（尤其蓝色、暗部、阴影边界）。

8. **Phase H：性能收敛（持续并行）**
- 内容：
  - 动态质量档：静止高质量、运动降样本。
  - 继续利用 macro accel/LOD；必要时分辨率缩放。
- 验收：
  - 1080p 保持 30+ FPS，静止质量高。

**建议执行顺序（推荐）**
1. 先做 `A+B`（没有数据对齐就会一直“调渲染背锅”）。  
2. 再做 `D+G`（最快看到“像不像 MV”）。  
3. 然后 `E+F`（把高级质感和稳定性补齐）。  
4. 最后 `H`（把画质落到可用帧率）。

**里程碑定义**
- M1：颜色/材质一致（数据层过关）。  
- M2：单帧截图主观接近 MV。  
- M3：动态观察下稳定、30+ FPS。  

如果你同意，我下一步先给你输出 **Phase A+B 的具体任务单**（文件级、测试命令级），然后你说“开始执行”我就直接按 TDD 落地。