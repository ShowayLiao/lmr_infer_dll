# LiMR 部署侧模型交付契约（部署运行时 v1.0）

- 版本：1.0（P3.4b）
- 日期：2026-12-07
- 适用：`lmr_infer` DLL / `TrtEngine` 部署运行时；P3 benchmark-v1 系列的部署侧加载与推理
- 对应算法侧文档：算法仓库 `F:\p1_e2e\LiMR-\docs\model_delivery_contract.md`（1.0，P3.4a）。
  两侧描述的是同一份模型交付语义；**运行时行为以本文件为准**，若发现冲突必须显式上报而不是静默按某一侧执行。
- 状态：部署侧契约草案，等待 Lead 评审后随 P3 冻结提交。

本文档回答一个问题：**什么样的 ONNX / TensorRT Engine 可以交给生产 DLL，加载与推理时哪些不满足
必须显式失败，而不是靠文件名或调用方约定去猜。**

---

## 1. 契约摘要（Deploy Engine）

一个可交付的 deploy engine 必须同时满足：

| 项 | 值 |
| --- | --- |
| 输入名 | `input`（唯一输入） |
| 输入 shape | 静态 `[1, 3, H, W]`，H = W = 目标分辨率（224/448/672/896/1120 中已声明支持的尺寸） |
| 输入 dtype / layout | `float32` / NCHW |
| 输入值域 | RGB，`[0, 1]`（图内做 ImageNet mean/std Normalize） |
| 输出 1 | `pred_score`：`float32 [1]`（校准后图像分数，已含部署阈值语义） |
| 输出 2 | `pred_label`：`bool [1]`（按部署阈值给出的图像级判定） |
| 输出 3 | `anomaly_map`：`float32 [1,1,T,T]` 或 `[1,T,T]`（校准后异常图，T 为输出空间尺寸） |
| 输出 4 | `pred_mask`：`bool [1,1,T,T]` 或 `[1,T,T]`（与 `anomaly_map` 同 shape 的像素级掩膜） |
| 精度 | TensorRT 11 强类型：**实际精度由 ONNX tensor dtype 决定**，deploy 构建为 FP32；TF32 在交付构建中关闭 |
| 序列化 | 与生产机 TensorRT 主版本一致的 `.engine` 文件（当前 TensorRT 11.1.0.106 / CUDA 12.4 / RTX 3060 sm_86） |

只有满足以上全部条件的 engine 才会被 `TrtEngine::load()` 归类为 `EngineRole::Deploy` 并允许进入
`lmr_infer()`。**缺任一输出（典型是 raw-only 引擎只有 `pred_score` + `anomaly_map`）必须在加载期拒绝。**

## 2. 加载契约与失败语义

入口：`lmr_create(engine_path, input_w, input_h, model_out_w, model_out_h, threshold)`；内部
`TrtEngine::load()`。规则：

1. **格式判别**：`.engine` 按序列化引擎直接反序列化并校验 IO 契约；`.onnx` 走“构建/复用缓存”路径；
   其他扩展名显式报错。
2. **静态引擎输入 shape 必须与调用方声明一致**，否则错误 `Engine input shape mismatch: engine [1,3,672,672]
   does not match requested [1,3,224,224]`，不得“将就”使用其它尺寸。
3. **动态引擎**（输入空间维为 -1）只支持 224/448 方形输入；其它尺寸在 `setInputShape` 阶段拒绝。
4. **IO 契约校验**（每次成功加载都执行）：唯一输入名必须为 `input` 且为 `float32 [1,3,H,W]`；
   `pred_score`（float32 `[1]`）、`pred_label`（bool `[1]`）、`anomaly_map`（float32，`[1,1,H,W]` 或
   `[1,H,W]`）、`pred_mask`（bool，与 anomaly_map 同 shape）必须齐全。
5. **raw-only 引擎拒绝**：缺 `pred_label` / `pred_mask` 时报
   `raw-only engine rejected: missing pred_label and/or pred_mask; ...`，即使引擎本身可反序列化。
6. **损坏/不兼容引擎**：反序列化失败必须携带 TensorRT 原始错误返回 `false`，`lastError()` 非空；不得崩溃、
   不得继续使用空 context。
7. `lastError()` 在每次 `load()` 开始时清空，失败后保留人类可读原因；`getEngineContract()` 只在 Deploy
   加载成功后填充。

**任何“不满足契约”的情况都必须是显式失败（返回 false + 明确错误），不得静默降级、不得换用其它引擎、
不得跳过输出校验。**

## 3. 预处理责任边界

DLL 接收调用方给出的原始 BGR 帧（`uint8`，H×W 由调用方传入），DLL 内部完成：

1. H2D 拷贝原始 BGR 帧；
2. NPP 双线性 resize 到 engine 输入尺寸（H_engine × W_engine）；
3. BGR → RGB、`/255` 得到 `[0,1]`；
4. 把该 RGB `[0,1]` NCHW buffer 交给 engine（**图内**做 ImageNet Normalize）；
5. 推理后按 `mask_mode` 返回结果：`0` = 图内 `pred_mask`；`1` = 用调用方 `threshold` 对
   `anomaly_map` 做阈值化（阈值 0–1）。

调用方责任：

- 不得自行 resize/crop/归一化后传入；传入的必须是原始 BGR `uint8` 帧；
- `model_out_w/h` 必须与 engine 输出 `anomaly_map` 空间尺寸一致；
- 中心裁剪（8/8 crop）在部署路径默认关闭，不得依赖它做尺寸对齐（P3.1 修复后预处理与 torchvision
  antialias resize 对齐，详见 `H:\LiMR-\reports\p3_e2e\03a_preprocess_root_cause.md`）；
- 部署阈值来自独立正常验证集校准，不从测试集调参。

## 4. 精度与 TF32 契约

- TensorRT 11 是 **strongly typed**：`BuilderFlag::FP16/BF16` 已被移除，builder 不再选择精度；
  **实际精度来自 ONNX tensor dtype**。旧文档里“引擎均为 FP16”的说法是 TRT10 时代结论，已作废。
- 交付/重建路径（`TrtEngine::load()` 从 ONNX 重建、converter、`buildEngineFile` 的部署用途）必须：
  - 以 FP32 ONNX 构建，得到 FP32 引擎；
  - **关闭 TF32**（`BuilderFlag::kTF32` cleared，日志输出 `[INFO] Builder TF32: disabled`），
    否则“fp32 引擎”会静默用 TF32 算术，实测数值与真 FP32 最大可差约 1.0e-2 量级（见 P0/P2 精度报告）；
  - 在日志与缓存名中如实标注“请求的精度 + TF32 策略”，但**不得**用文件名反推实际精度。
- 加载期以引擎实际 IO dtype 为准；`requested_precision` 只作为请求记录（缓存命名、日志），
  在 TRT11 下请求 FP16 会输出 `[WARN] Requested FP16, but TensorRT >= 11 follows the ONNX tensor dtypes`。
- 实验 A 臂等研究用构建允许保留 TF32（仅 `buildEngineFile` 且显式调用方选择），产物不得进入部署交付。

## 5. Engine 缓存契约（ONNX 运行时构建路径）

缓存名格式（`TrtEngine::getEngineCachePath`，schema = 2）：

```
<onnx_stem>.<H>x<W>.onnx-<ONNX 字节 FNV-1a 64 位 16 hex>.<tf32off|tf32on>.req<fp32|fp16|int8>.s<schema>.engine
```

含义（五要素，全部进入同一文件名）：

| 要素 | 编码 | 说明 |
| --- | --- | --- |
| 来源 ONNX 内容 | `.onnx-<fnv16>` | 对 ONNX 文件字节做 FNV-1a 64（非文件路径、非 mtime） |
| 输入 shape | `.<H>x<W>` | profile/请求尺寸 |
| 请求精度 | `.req<precision>` | 请求而非实际精度（TRT11 以 ONNX dtype 为准） |
| TF32 策略 | `.tf32off` / `.tf32on` | 部署重建恒为 off |
| 缓存 schema | `.s2` | 命名/语义变更时 bump，旧缓存自然不复用 |

复用与重建立场：

- 缓存存在且 mtime ≥ ONNX mtime：尝试复用；只有 `loadFromPlan + 输入 shape + deploy IO 契约`全部通过才返回成功。
- **缓存存在但不满足契约**：必须返回明确错误并拒绝静默重建/覆盖，例如
  `Cached engine '<path>' does not satisfy the delivery contract: <reason>. Refusing to silently rebuild;
  delete the cache file or rebuild it explicitly.` 由操作者显式删除或重建。
- 缓存旧于 ONNX：允许重建，但重建必须走部署策略（FP32 + TF32 off），并写回符合上表命名的新缓存。
- 静态 ONNX 的实际输入 shape 与请求尺寸不一致时：构建后发现的引擎不得保留，报错并删除该缓存文件。
- **禁止**仅凭文件名或调用方枚举判定精度；缓存名只是 identity，实际精度/契约以引擎 IO 为准。

## 6. raw 与 deploy 语义

| 导出类型 | 输出 | 用途 | 能否进 DLL |
| --- | --- | --- | --- |
| deploy（生产） | `pred_score` + `pred_label` + `anomaly_map` + `pred_mask` | 部署推理、交付、跨后端验收 | 是（唯一的允许类型） |
| raw（研究/诊断） | `pred_score` + `anomaly_map` | P2/P3 数值对比、消融、诊断；`pred_label`/`pred_mask` 即使存在也可能是基于 0.5 原始阈值的诊断值 | **否**（加载期显式拒绝） |

`pred_label`/`pred_mask` 的部署阈值语义（校准后 anomaly_map 阈值恒 0.5 等）由算法侧契约定义，
部署侧只消费其输出，不在 DLL 内二次校准。

## 7. 静态 / 动态 shape

- 静态输入（推荐）：ONNX 输入为具体 `[1,3,H,W]`，engine 直接绑定该尺寸；多分辨率交付 = 每个尺寸一份静态引擎。
- 动态输入：仅支持 224/448 方形（受 `InputShape.h` 的空间范围约束与优化 profile 限制）；896/1120 必须静态。
- 交付清单必须写明每份 engine 的输入尺寸、静态/动态、ONNX/engine SHA256。

## 8. 哈希、版本与可追溯性

- 每份交付必须记录：ONNX 路径 + SHA256、engine 路径 + SHA256、构建元数据 JSON（converter/`buildEngineFile`
  的 meta：输入尺寸、精度、TF32、TensorRT/CUDA/driver/GPU、构建耗时、命令行）、构建日志。
- 本机 TensorRT 11.1.0.106 构建的引擎不可保证逐位可复现（同参两次构建 SHA256 可不同），因此**逐次记录
  engine SHA256**，行为/数值复现优先于字节复现。
- TensorRT 主版本不匹配的引擎不得交付（反序列化会显式失败）；CUDA/驱动版本在 meta 中记录，跨机部署前核对。

## 9. 不兼容错误清单（必须显式）

| 场景 | 期望错误（`lastError()`） |
| --- | --- |
| 扩展名非 .onnx/.engine | `Unsupported model format: ...` |
| 引擎损坏/版本不兼容 | `Failed to load plan: Failed to deserialize engine` |
| 输入 shape 与请求不符 | `Engine input shape mismatch: ...` |
| 缺四输出（raw-only） | `raw-only engine rejected: missing pred_label and/or pred_mask; ...` |
| 输入/输出 dtype/shape 不符契约 | `Delivery contract violation: ...` |
| 缓存存在但契约不满足 | `Cached engine '...' does not satisfy the delivery contract: ...` |
| ONNX 实际输入 shape 与请求不符 | `ONNX input shape [...] does not match requested [...]; engine cache was not kept` |
| TF32 策略无法应用 | `Failed to apply the requested TF32 policy` |

## 10. 版本记录

| 版本 | 日期 | 变更 |
| --- | --- | --- |
| 1.0 | 2026-12-07 | 首版：deploy 四输出契约、raw-only 拒绝、缓存五要素命名、TF32/精度显式化、错误清单 |

## 11. 明确不做（本阶段）

- 不承诺 raw 引擎可部署；不承诺 FP16 deploy 引擎（TRT11 下请求 FP16 不保证生效）。
- 不承诺动态 896/1120；多分辨率交付按“静态引擎矩阵”进行（P3.5b）。
- 不重新训练、不重新校准、不改算法侧阈值语义；数值一致性问题由 P3.1/P3.2 单独处理。
- 本文件不替代算法侧契约：两侧共同构成“模型交付契约 1.0”。
