# 根因定位报告：FP16 TensorRT 数值异常

> 本文所有结论都由**真实 TensorRT 引擎在真实 GPU 上的中间张量实测值**支撑。
> 凡是推断、凡是未取到的证据，都会明确标注。
> 中间张量清单见 `first_failure.md`；合并后的完整表见 `tensor_diff.csv`（239 行 × 30 列）；
> 转换侧审计见 `conversion_audit.md`；修复实验见 `fix_experiment.csv`。

---

## 0. 一句话根因

**FP16 的动态范围（最大有限值 65504）装不下这个模型的中间量。
模型里有两类张量的数值量级天然达到 1e5 ~ 5e8 ——
编码器里 LayerNorm 的"平方"步（`Mul(x, x)`，峰值 5.386e8 = 上限的 8222 倍）
与尾部余弦相似度链里的"范数平方乘积"（`Mul(‖a‖², ‖b‖²)`，峰值 2.605e6 = 39.8 倍）。
它们在 FP16 下上溢成 Inf，Inf 继续参与后续运算后产生两种完全不同的破坏形式：**

| | 672（`limr_print`） | 1120（`limr_aebad`） |
|---|---|---|
| 破坏形式 | **Inf 进卷积/LayerNorm → NaN → 全图异常图全 NaN** | **Inf ÷ Inf = 0 → `1−cos` 被顶满成 1.0 → 上采样求和 → 过分割** |
| 表面症状 | 异常图 451 584 个元素**全 NaN**，`pred_score`=0，`pred_label` 由 1 翻成 **0** | **无 NaN**，`pred_label` 仍然是 1（**不会报警**），掩膜从 284 298 px 涨到 **467 705 px**，IoU **0.6048** |
| 首个溢出点 | `Conv` `/model/encoder/stage2.0/block/conv_3x3/Conv`（fp32 峰值 121 347.9 = **1.853×**） | `Mul` `/model/Mul_7`（74 917.2 = 1.144×）、`Mul` `/model/Mul_11`（312 518.7 = **4.771×**） |
| 最小修复 | 28 个节点提升到 fp32 | **4 个节点**提升到 fp32 |

**这不是"FP16 ONNX 转换错误"，也不是"TensorRT 的 bug"，而是"FP16 这个精度本身装不下该模型"。**
证据是同一份 fp16 ONNX 在 ORT-CPU 上完全正常、在真实 fp16 TRT 引擎上崩溃（见 §5）。
额外必须说清的一点：1120 的两次"混合精度"尝试之所以失败，是因为它们保 fp32 的名单里
**既没有 Conv 也没有 Mul**，等于什么都没保住（见 §4.3）。

---

## 1. 七问逐条回答

### Q1：哪个中间张量最先出现 NaN/Inf？

| 模型 | 首个非有限张量 | 产生它的节点 | OpType | 实测：非有限 / Inf | fp32 参考峰值 | 超限倍数 |
|---|---|---|---|---|---|---|
| 672 | `/model/encoder/stage2.0/block/conv_3x3/Conv_output_0` | `/model/encoder/stage2.0/block/conv_3x3/Conv` | **Conv** | 2970 个 Inf（其中 4 个饱和到 65504） | 121 347.898 437 5 | **1.853×** |
| 1120 | `/model/Mul_7_output_0` | `/model/Mul_7` | **Mul** | 2 个 Inf | 74 917.242 187 5 | **1.144×** |

**归因的关键判据**：672 那个 Conv 的**输入是健康的**——
最后一个健康张量是 `/model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0`
（\|max\| 24624，占上限 0.376×，0 个非有限）。
输入健康 / 权重健康 / 输出溢出 ⇒ **这个 Conv 自己是肇事者，不是受害者**。

1120 侧同理：`/model/Mul_3_output_0`（0.454×，0 个非有限）健康，下游 `/model/Mul_7` 溢出，
`Mul_7` 的两个输入 `/model/ReduceSum_4_output_0`、`/model/ReduceSum_5_output_0`
在诊断引擎里可见且有限（fp32 参考 25.9 / 246.9 量级）。
⇒ **"分子乘积"这一步是肇事者**。

### Q2：如果没有 NaN，显著偏差最先出现在哪里？（1120）

1120 全程没有 NaN，所以要分三个层次回答，不能混为一谈：

| 判据 | 张量 | 数值 |
|---|---|---|
| 首个出现 **Inf** | `/model/Mul_7_output_0` | 2 个 Inf（fp32 74 917.2 = 1.144× 上限） |
| 首个**语义级**错误（输出被顶到定义域边界） | `/model/Sub_1_output_0` | max = **1.0**（fp32 应为 0.236 073 195，绝对误差 0.9027，相对误差 **9.274**） |
| 相对误差最大处 | `/model/Sub_2_output_0` | rel **33.99**（max = 1.0，fp32 应为 0.346 719 086） |
| 最终落到异常图上的最大偏差 | `/model/Add_2_output_0` | 2.0645 vs fp32 0.620 636 880（绝对误差 **1.683 06**，相对误差 13.5） |

注意 `/model/Sub_output_0`（第一个尺度）的相对误差 0.631 看起来也不小，
但它的**绝对**误差只有 0.0164，且 fp32 值本身就是 0.184 5 的小量——
这是 `1−cos` 在小角度处"有效数字被减掉"的正常现象，不是溢出。
真正的量级断层出现在 `Mul_7`（1.144× 上限）之后。

### Q3：问题出在 Teacher / Student / FPN / 后处理 的哪一部分？

模块归属（按 ONNX 节点名前缀统计，全图 1244 个节点）：
`encoder` 777、`decoder` 150、`model(顶层/后处理段)` 147、**`teacher` 70**、
`pre_processor` 46、`post_processor` 18。

| 模块 | 672 | 1120 |
|---|---|---|
| `pre_processor` | 健康（峰值 0.98） | 健康（峰值 0.97） |
| **`teacher`（70 个节点，ResNet 式 feature_extractor）** | **完全健康** | **完全健康** |
| `encoder`（**Student**） | **肇事**：stage2.0 的 3×3 Conv 溢出，随后 LayerNorm 平方步到 8222× | 健康（最大张量 0.176×） |
| `decoder` | 被上游污染 | 健康 |
| **后处理段（顶层余弦相似度链 + Resize + 求和）** | 被上游污染至全 NaN | **肇事**：`Mul_7`/`Mul_11` 溢出 |

**Teacher 的排除有实测数据支撑**：两个模型各 69 个 teacher 张量进了幅值扫描，
最大 fp32 \|max\| 分别只有 **49.382** 与 **49.973**，即 **0.00075× / 0.00076×** 的 fp16 上限，
连 5 万倍的余量都还有。**没有任何 teacher 张量进入超限名单。**

**结论**：
* **672 的根因在 Student 的 encoder**（stage2.0），后处理段是受害者；
* **1120 的根因在后处理段**（余弦相似度链），encoder/decoder/teacher 全部干净；
* 两个模型**共同的危险区域**是"平方/乘积型能量量"——LayerNorm 的 `x²` 与余弦的 `‖a‖²‖b‖²`。

**关于 Teacher 的一句必要补充**（避免被误读成"Teacher 无关"）：
Teacher 的**特征确实参与**余弦链——它就是被比较的那一侧 `b`
（`/model/teacher/feature_extractor/layer3/layer3.5/act2/Relu_output_0` 等）。
而且从幅值看，Teacher 侧的能量还更大：`Σb²` 达 **10 223.6 / 10 283.8**，
而 Student 侧 `Σa²` 只有 **345.3 / 41.4**——即乘积的"大因子"来自 Teacher 特征。
**但 Teacher 自己完全没有溢出**（它最大的中间张量是 49.38 / 49.97，占上限 0.000 75×），
溢出发生在"把两侧范数平方相乘"的那一步。
所以准确的表述是：**Teacher 提供了量级，Student×Teacher 的乘积触发了溢出，两者都不需要改权重。**

### Q4：ONNX 节点名、OpType、输入/输出 dtype？

**672 的肇事节点**（取自 `limr_print_672.fp16_full.onnx`，fp16 图内的 dtype）：

```
节点名   : /model/encoder/stage2.0/block/conv_3x3/Conv
OpType   : Conv
输入     : /model/encoder/stage2.0/block/exp_1x1_act/LeakyRelu_output_0  float16  [N,448,H,W]
           onnx::Conv_2162 (权重 initializer)                            [448,1,3,3]
           onnx::Conv_2163 (偏置 initializer)                            [448]
输出     : /model/encoder/stage2.0/block/conv_3x3/Conv_output_0          float16  [N,448,84,84]
```

**672 的次生肇事节点**（LayerNorm 的平方步，量级最大）：

```
节点名   : /model/encoder/stage2.1/global_rep/global_rep.0/pre_norm_attn/pre_norm_attn.0/Mul
OpType   : Mul
输入     : .../pre_norm_attn.0/Sub_output_0   float16   （同一个张量喂两次 → 即 x*x）
输出     : .../pre_norm_attn.0/Mul_output_0   float16   fp32 峰值 538 609 472 = 8222.5× 上限
```

**1120 的肇事节点**：

```
节点名   : /model/Mul_7      OpType: Mul
输入     : /model/ReduceSum_4_output_0  float16      （‖a‖²）
           /model/ReduceSum_5_output_0  float16      （‖b‖²）
输出     : /model/Mul_7_output_0        float16  [1,140,140]   fp32 峰值 74 917.24 = 1.144×

节点名   : /model/Mul_11     OpType: Mul
输入     : /model/ReduceSum_7_output_0  float16
           /model/ReduceSum_8_output_0  float16
输出     : /model/Mul_11_output_0       float16  [1,70,70]    fp32 峰值 312 518.69 = 4.771×

节点名   : /model/Sqrt_1     OpType: Sqrt   输入 /model/Mul_7_output_0   → 2 个 Inf
节点名   : /model/Sqrt_2     OpType: Sqrt   输入 /model/Mul_11_output_0  → 1033 个 Inf
```

**两条链的完整结构**（两个模型逐节点同名，只有幅值不同）：

| 尺度 | 点积分子 | a 的范数平方 | b 的范数平方 | **乘积（溢出点）** | √ | Max(eps) | Div | Sub = 1−Div |
|---|---|---|---|---|---|---|---|---|
| 1（280×280） | `/model/Mul` → `ReduceSum` | `/model/Mul_1`(a²) → `ReduceSum_1` | `/model/Mul_2`(b²) → `ReduceSum_2` | **`/model/Mul_3`** | `Sqrt` | `Max`(Constant_4) | `Div` | `Sub`(Constant_5) |
| 2（140×140） | `/model/Mul_4` → `ReduceSum_3` | `/model/Mul_5` → `ReduceSum_4` | `/model/Mul_6` → `ReduceSum_5` | **`/model/Mul_7`** | `Sqrt_1` | `Max_1`(Constant_16) | `Div_1` | `Sub_1`(Constant_17) |
| 3（70×70） | `/model/Mul_8` → `ReduceSum_6` | `/model/Mul_9` → `ReduceSum_7` | `/model/Mul_10` → `ReduceSum_8` | **`/model/Mul_11`** | `Sqrt_2` | `Max_2`(Constant_28) | `Div_2` | `Sub_2`(Constant_29) |

其中：
* **a = Student 的 decoder 特征**：
  尺度 1/2/3 分别是 `/model/decoder/conv_proj.3/conv_proj.3.1/norm/Add_1_output_0`、
  `/model/decoder/conv_proj.2/conv_proj.2.1/norm/Add_1_output_0`、
  `/model/decoder/conv_proj.1/conv_proj.1.1/norm/Add_1_output_0`；
* **b = Teacher 的特征**：
  尺度 1/2/3 分别是 `/model/teacher/feature_extractor/layer1/layer1.2/act2/Relu_output_0`、
  `/model/teacher/feature_extractor/layer2/layer2.3/act2/Relu_output_0`、
  `/model/teacher/feature_extractor/layer3/layer3.5/act2/Relu_output_0`。

所以这条链在语义上就是 **Student 特征与 Teacher 特征之间的余弦相似度**，
`1 − cos` 越小表示越相似，最后汇总成异常图。

```
每个尺度 s ∈ {1,2,3}：
  Mul_1/5/9   = a×a                  （Student 特征平方步）
  Mul_2/6/10  = b×b                  （Teacher 特征平方步）
  ReduceSum_* = Σ a²、Σ b²            （范数平方）
  Mul_3/7/11  = Σa² × Σb²            ← ★ 溢出点：两个因子本身都不超限，乘积超限
  Sqrt / Max(eps)                     ← √Inf = Inf；Max 的 eps 下限被钳到 5.96e-8，挡不住 Inf
  Div_*       = Σ(a·b) / Sqrt         ← 有限值 ÷ Inf = 0
  Sub_*       = 1 − Div_*             ← 语义被顶满成 1.0
  Unsqueeze → Slice/Cast/Concat → Resize_*   （双线性上采样，size 由 If 分支给出）
Add_2 = Resize + Resize_1 + Resize_2   ← 异常图（Pad→33×33 高斯 Conv→仿射归一化前）
```

**"乘积越界"这件事必须点出来——两个因子各自都在安全区：**

| 张量 | 672 fp32 峰值 | 占上限 | 1120 fp32 峰值 | 占上限 |
|---|---|---|---|---|
| Student 特征 `conv_proj.3/…/Add_1_output_0` | 4.6908 | 0.000 07× | 1.8922 | 0.000 03× |
| Teacher 特征 `layer1/layer1.2/act2/Relu_output_0` | 23.0047 | 0.000 35× | 23.8322 | 0.000 36× |
| `Mul_1`（a²） | 22.0036 | 0.000 34× | 3.5805 | 0.000 05× |
| `Mul_2`（b²） | 529.2153 | 0.008× | 567.9727 | 0.009× |
| `Mul_9`（a²，细尺度） | 31.6331 | 0.000 48× | 5.8970 | 0.000 09× |
| `Mul_10`（b²，细尺度） | 2 438.5779 | 0.037× | 2 497.3225 | 0.038× |
| `ReduceSum_1`（Σa²） | 85.1516 | 0.001 3× | 14.3594 | 0.000 22× |
| `ReduceSum_2`（Σb²） | 2 632.8699 | 0.040× | 2 618.2729 | 0.040× |
| `ReduceSum_7`（Σa²） | 345.2898 | 0.005 3× | 41.3861 | 0.000 63× |
| **`ReduceSum_8`（Σb²）** | **10 223.6426** | **0.156×** | **10 283.8320** | **0.157×** |
| ⇒ 乘积 `/model/Mul_11` | **2 604 988.25** | **39.768×** ← 越界 | **312 518.6875** | **4.771×** ← 越界 |

**结论：没有任何单个因子接近 65504（最大的 `ReduceSum_8` 只到 0.157×），
是"乘积"这一步把 1e2 × 1e4 = 1e6 推过了上限。**
这也是为什么"给它加 eps、把除法保护起来"都没用——
问题不在除零，在**分子本身就溢出了**。

`Resize` 的目标尺寸由 `/model/If`、`If_1`、`If_2` 三个子图算出（`Shape`→`Gather`→`Equal`→`If`），
这就是 §4.4 说的"`Add_2` 的 shape 由 `If` 决定"。

**`Add_2` 的输入之一是 `If_2` 的输出**（三处 `Resize` 的 size 由 `If` 分支给出），
这也解释了为什么 `Add_2` 的输出 shape 在 fp16 图里显示为 `[]`（dim 由 `If` 决定），
而运行时是实打实的 `[1,672,672]` / `[1,1120,1120]`（诊断引擎实测）。

### Q5：是 FP16 ONNX **转换**问题，还是 TensorRT **执行**问题？

**是执行问题（fp16 数值范围不足），不是转换问题。** 三条独立证据：

1. **转换可复现且结构无损**（`conversion_audit.md`）：
   SHA256 逐字节一致；`onnx.checker` OK；shape inference OK；
   节点数 1241→1244，`op_delta` 只有 `Cast 16→19 (+3)`；
   `非零→0` **0 处**；`有限→Inf` **0 处**；`If` 的 6 个分支同构且输出 1→10。

2. **同一份 fp16 ONNX 在 ORT-CPU 上不出错**：

   | | 672 | 1120 |
   |---|---|---|
   | ORT fp16 (R2) | 全有限，正常 | IoU **0.984 800 7** |
   | TRT fp16 (R3) | **451 584 个 NaN** | IoU **0.604 817 4** |

   且 ORT 的 fp16 值经探针验证是"舍入式抽样"而非"传播式执行"：
   1120 里 `/model/Mul_11` 的 fp16 值已经有 1034 个 Inf，
   而下游 `/model/Sqrt_2` 仍是 560（≈ √312 518，即 **fp32 的值**）。
   原因是 ORT-CPU 没有原生 fp16 内核，它按 fp32 计算、只在边界舍入，
   优化器还会把相邻的 `Cast(fp32→fp16)`/`Cast(fp16→fp32)` 对消掉。

3. **TRT 自己在构建期就发出了警告**：
   `Running layernorm after self-attention with FP16 Reduce or Pow may cause overflow.`
   这句警告指向的就是 §1 表里那 5 个 5.386e8 的 LayerNorm 平方步。

**因此**：转换只是"忠实地把模型表达成 fp16"，而 fp16 的表达能力装不下这个模型。
**不能把责任推给转换器，也不能说成是"TensorRT 的 bug"**——
TRT 忠实地执行了 fp16 的 IEEE 规则（溢出到 Inf），这是 fp16 的既定语义。

### Q6：上溢 / 下溢 / 除零 / 精度损失 / 其他？

| 机制 | 是否发生 | 证据 |
|---|---|---|
| **上溢（overflow）** | **是，主因** | 672：Conv 输出 fp32 121 347.9 = 1.853×、LayerNorm 平方 5.386e8 = 8222×、`Mul_11` 2.605e6 = 39.8×；1120：`Mul_11` 312 518.7 = 4.771×、`Mul_7` 74 917.2 = 1.144×。溢出后 fp16 表示为 +Inf（部分采样点饱和到 65504） |
| **NaN** | 是，但是**二次产物**，不是独立根因 | 672 里 Inf 进卷积 → `Inf×0` = NaN；Inf 进 LayerNorm → `Inf−Inf` = NaN。实测 `local_rep.0.0/Conv` 输出 346 173 个 Inf **+** 1 265 981 个 NaN —— 两种都有，且 Inf 出现在前 |
| **下溢（underflow）** | 有，但**无害** | 权重往返把 3988/25 774 252 个元素（0.0155%）从 <6e-8 抬到 5.96e-8；LayerNorm eps 1e-6 落在 fp16 次正规区（fp16 最小正规数 6.103 515 625e-05），仍为正、仍有限。**没有任何"eps 变成 0"的条目** |
| **除零** | **没有发生** | 三个 `Max(eps)` 下限把分母钳在 ≥5.96e-8。1120 里 `Div_1`/`Div_2` 的 0 值来自"有限值 ÷ **Inf**"，不是 ÷0（实测 `Div_1` 有 2 个 0、`Div_2` 有 1033 个 0，与上游 Inf 数**一一对应**） |
| **精度损失** | 有，量级 4.88e-4（fp16 eps），不是根因 | 所有初始化的往返最大相对误差都是 4.879e-04 ~ 4.880e-04；`Multiply`/`Sub` 等单算子的实测相对误差在 1e-2 ~ 1e-3 量级，**不足以把 0.236 变成 1.0** |
| **其他** | 无 | 未见 NaN 权重、未见常量被替换成 Inf、未见 shape 计算错误 |

**一句话**：**上溢是唯一的根因机制，NaN 是上溢后的二次产物，
下溢与精度损失都存在但都在无害量级，除零根本没有发生。**

### Q7：局部 FP32 恢复能否消除错误？

**能，而且是"只需局部"就够。**

| 模型 | 提升到 fp32 的节点 | 效果 |
|---|---|---|
| 672 | **28 个**（3 个 Conv + 1 个 LeakyRelu + 5 组 LayerNorm + 6 组 attn/ffn + global_rep.2/3 + 尾部 `Mul_3/7/11` + 3 个 `Sqrt`） | 全部被监视张量 0 个非有限；异常图峰值误差 8.946 448 564 529 419e-3；`pred_score` 相对误差 2.442e-4；`pred_label` 恢复一致（1 vs 1）；IoU **0.959 625 7** |
| 1120 | **4 个**（`/model/Mul_7`、`/model/Mul_11`、`/model/Sqrt_1`、`/model/Sqrt_2`；**全部权重仍保持 fp16**） | 22 个被监视张量 0 个非有限；`Sub_1` 回到 0.238 28（fp32 0.236 07）、`Sub_2` 回到 0.343 75（fp32 0.346 72）、`Add_2` 回到 0.621 09（fp32 0.620 64）；异常图峰值误差 **0.023 770 9**（比 fp16_full 的 0.785 75 好 33 倍）；IoU **0.969 237 7** |

**"没有 NaN"不等于修好了**，所以下面 §3 用任务书的 6 条验证项逐条验证。
另外要特别注意：**1120 的修复只需要动 4 个 `Mul`/`Sqrt`，权重一个都不用碰**，
这本身就印证了"根因是 fp16 的动态范围，而不是权重的精度"。

---

## 2. 两条错误传播链（完整、逐跳有实测数值）

### 2.1 672：Inf → NaN → 全图异常图全 NaN

```
stage1.1 conv_3x3_act/LeakyRelu    |max| 24624        0.376× 上限            ← 最后一个健康张量
   │  Conv（输入健康、权重健康，只是输出峰值 1.853× 超限）
   ▼
stage2.0 conv_3x3/Conv             2970 Inf                                  ← 首个非有限
   ▼  LeakyRelu
stage2.0 conv_3x3_act/LeakyRelu    2970 Inf
   ▼  red_1x1/Conv（Inf 进卷积）
stage2.0 red_1x1/Conv              1 330 560 Inf
   ▼  local_rep.0.0/Conv（Inf×0 → 开始出现 NaN）
stage2.1 local_rep.0.0/Conv        1 612 154 非有限 = 346 173 Inf + 1 265 981 NaN
   ▼  LayerNorm 平方步 Mul(x,x)
stage2.1 pre_norm_attn.0/Mul       1 288 938 非有限；fp32 峰值 5.385 594 88e8 = 8221.8× 上限
   ▼  ReduceMean_2 → Sqrt → …
stage2.1 global_rep.2/Mul          1 580 544 非有限（全 NaN）
   ▼
stage4.1 global_rep.3/Mul          197 568 非有限（fp32 峰值 81 750.08 = 1.248× 上限）
   ▼  尾部余弦链，每个尺度都是 Mul → Sqrt → Max(eps) → Div → Sub(1−cos)
/model/Mul_3                       28 224 全 NaN（fp32 峰值 205 740.63 = 3.141×）
/model/Mul_7                        7 056 全 NaN（fp32 峰值 658 673.56 = 10.055×）
/model/Mul_11                       1 764 全 NaN（fp32 峰值 2 604 988.25 = 39.768×）
   ▼  Resize → Add → Add_1
/model/Add_2                      451 584 全 NaN
   ▼  仿射归一化 (x−thr)/k+c → Clip
anomaly_map                        451 584 个元素全 NaN    ← 交付给产线的异常图
   ▼
pred_score 0.0（fp32 0.821 489 69）→ pred_label 0（fp32 为 1）→ 掩膜 0 px → IoU 0.0
```

**传播的"形状"**：Inf 出现在 2970 个元素（占该层 0.094%），
到 `Add_2` 时已经变成 **451 584 个元素 100% NaN**。
原因是 NaN 具有传染性：LayerNorm 的均值/方差一步就把 NaN 抹到整条通道上，
而 `Add_2` 是三个尺度的求和 → 任一路 NaN 就污染整图。

### 2.2 1120：Inf → 0 → 顶满 → 过分割（**全程无 NaN**）

```
编码器全程健康：最大编码器张量 stage4.1/global_rep.3/Mul 只有 0.176× 上限
   │  尾部余弦链
   ▼
粗尺度 /model/Mul_3        |max| 0.454× 上限    健康
中尺度 /model/Mul_7        fp32 74 917.24 = 1.144×  → 2 个元素 Inf        ← 首个非有限
   ▼
/model/Sqrt_1 = √Inf = Inf（2 个）
   ▼
/model/Div_1 = 有限值 ÷ Inf = 0.0（2 个 0，与上游 Inf 数一一对应）
   ▼
/model/Sub_1 = 1 − 0 = 1.0     （fp32 应为 0.236 073 195，相对误差 9.274）  ← 语义被顶满
   ▼  Resize 双线性上采样
/model/Resize_1 = 0.975 585 937 5  （fp32 0.227 295 920）
   ▼
细尺度 /model/Mul_11       fp32 312 518.6875 = 4.771× → 1033 个 Inf（另 1 个饱和到 65504）
   ▼
/model/Sqrt_2 = Inf（1033 个）→ /model/Div_2 = 0.0（1033 个）
   ▼
/model/Sub_2 = 1.0              （fp32 应为 0.346 719 086，相对误差 33.99）  ← 语义被顶满
   ▼  Resize_2 上采样
/model/Add_2 = 2.064 453 125    （fp32 0.620 636 880，绝对误差 1.683 06）
   ▼  Pad → 33×33 高斯 → 仿射归一化 → Clip
anomaly_map 峰值被抬高 → 阈值 0.5 以上的连通区域大面积扩张
   ▼
pred_mask 284 298 px → 467 705 px（IoU 0.604 817 4）；pred_label 1 vs 1（一致）
```

**为什么这个比 672 更危险**：它**不产生 NaN、不翻转 `pred_label`、没有构建期报错**。
`Inf ÷ Inf` 被 fp16 定义成 0，再经 `1−0` 变成 1.0——
一个"最异常"的值，恰好是"漏检转换成过检"的方向。
如果没人做逐像素比对，它会在产线上静静地过分割。

**为什么 `trtexec` 全图扫描也扫不到它**：`Mul_7 → Sqrt_1 → Max_1 → Div_1 → Sub_1`
被融合进同一个 pointwise 区域，Inf 只存在于 kernel 内部的寄存器里；
区域**输出** `Sub_1` 已经是有限的 1.0。
672 的 1248 个张量里能看到 28 个 Inf（首个正是 `stage2.0/conv_3x3/Conv_output_0`），
而 1120 的 936 个张量里 **一个 Inf 都没有**。
**只有把中间张量显式声明成图输出，Inf 才会现形。**

---

## 3. 最小修复的验证（任务书 6 条验证项，逐条对答）

任务书原文：**"不能只以消除 NaN 为成功标准。"** 因此逐条验证：

| # | 验证项 | 672 fp16_minfix | 1120 fp16_minfix | 判定 |
|---|---|---|---|---|
| 1 | 第一个错误 Tensor 是否恢复正常 | `/model/encoder/stage2.0/block/conv_3x3/Conv_output_0`：**Inf 2970 → 0** | `/model/Mul_7_output_0`：**Inf 2 → 0**；`/model/Mul_11_output_0`：**Inf 1033 → 0** | ✔ |
| 2 | 下游 NaN/Inf 是否消失 | 全部 13 个监视张量 0 非有限（含 `Add_2`：451 584 → **0**） | 全部 22 个监视张量 0 非有限 | ✔ |
| 3 | Anomaly Map 是否接近 FP32 | 峰值绝对误差 **8.946 448 564 529 419e-3**，范围 0.0649..0.7925（参考 0.0668..0.7924），平均绝对误差 1.707 278 8e-3 | 峰值绝对误差 **0.023 770 928 382 873 535**（fp16_full 是 0.785 75，**改善 33 倍**），平均绝对误差 2.280 548 9e-3 | ✔ |
| 4 | Image Score 是否接近 FP32 | `pred_score` 0.821 289 062 5 vs 0.821 489 691 734 314，绝对差 2.006 292e-4，相对差 **2.442e-4** | 1.0 vs 1.0，绝对差 **0.0** | ✔ |
| 5 | Pred Label / Pred Mask 是否恢复一致 | `pred_label` **0 → 1**，与 fp32 **一致**；掩膜 24 471 → 23 483 px，不一致 988 px，**IoU 0.959 625 7** | `pred_label` 1 vs 1 一致（本来就没翻）；掩膜 284 298 → 283 128 px，不一致 8 864 px，**IoU 0.969 237 7**（fp16_full 是 0.6048） | ✔ |
| 6 | 性能及显存是否仍存在优势 | 20.21 ms / 108.10 MiB vs fp32 32.15 ms / 260.13 MiB → **1.59× 提速、2.41× 省显存** | 44.12 ms / 271.56 MiB vs fp32 86.59 ms / 727.34 MiB → **1.96× 提速、2.68× 省显存** | ✔ |

### 3.1 残留的掩膜不一致像素，到底是什么？

任务书不允许"只报 IoU"，所以对不一致像素做了专门分析
（可复现脚本 `tools/residual_mismatch.py`，输出 `out/residual_mismatch.csv`）：
对每个不一致像素计算"到阈值 0.5 的余量"，并与该引擎自身异常图的实测峰值误差比较。

| | 672 fp16_minfix | 1120 fp16_minfix |
|---|---|---|
| 不一致像素 | 988 | 8 864 |
| 到阈值余量 p50 / p99 / max | 7.66e-04 / 2.69e-03 / **3.22e-03** | 9.77e-04 / 5.13e-03 / **9.20e-03** |
| 该引擎 map 峰值绝对误差 | 8.946e-03 | 2.377e-02 |
| 余量 ≤ 峰值误差（即"误差带内抖动"） | **988 / 988 = 100%** | **8 864 / 8 864 = 100%** |
| 误差带外像素 | **0** | **0** |

**⇒ 所有残留不一致都落在"异常图自身的误差带"内，不是结构性错误。**
对照之下，1120 **fp16_full** 的 185 179 个不一致像素，到阈值的余量 p50 = 5.82e-02、
p90 = 2.13e-01，**远离阈值带**——那是真正的结构性过分割，两者性质完全不同。

**阈值未被改动**：全程使用生产阈值 0.5（`tools/residual_mismatch.py` 里 `THR = 0.5` 只是读数，不参与任何修复）。

### 3.2 性能与显存的读数方式（避免夸大）

300 次迭代 × 3 轮，CUDA Graph 关闭，辅助流数量记录在案（`actual_aux`）。
由于存在偶发长尾（672 fp16_full 的 max 到过 49.93 ms），**均值与中位数都给**：

| 引擎 | 均值 ms | p50 ms | p95 ms | 设备显存 MiB | 辅助流 |
|---|---|---|---|---|---|
| 672 fp32 | 32.15 | 31.59 | 34.59 | 260.13 | 2 |
| 672 **fp16_full（坏的）** | 18.47 | 17.12 | 26.95 | 97.76 | 2 |
| 672 **fp16_minfix** | 20.21 | 18.84 | 27.77 | 108.10 | 2 |
| 672 fp16_mixed | 24.55 | 21.86 | 38.22 | 99.05 | 1 |
| 672 fp16_normfp32 | 24.12 | 22.08 | 34.18 | 103.36 | 1 |
| 1120 fp32 | 86.59 | 86.52 | 89.92 | 727.34 | 2 |
| 1120 **fp16_full（坏的）** | 43.72 | 43.56 | 46.21 | 271.56 | 2 |
| 1120 **fp16_minfix** | 44.12 | 43.86 | 46.20 | 271.56 | 2 |

* 672 按均值 1.59×、按 p50 1.68×；显存 2.41×。
* 1120 按均值 1.96×、按 p50 1.97×；显存 2.68×。
* **fp16_minfix 比 fp16_full 慢 1.7 ms（672）/ 0.4 ms（1120）**，这是把 28 / 4 个节点
  拉回 fp32 付的代价，**如实记录**。
* **诊断引擎的耗时不可用于性能结论**（把张量声明为图输出会禁止该边界的融合）。
  上表全部来自**未改图的生产变体引擎**。

---

## 4. 八个最终问题

### 4.1 第一个 FP16 错误出在哪个节点/张量？

* **672**：张量 `/model/encoder/stage2.0/block/conv_3x3/Conv_output_0`，
  节点 `/model/encoder/stage2.0/block/conv_3x3/Conv`（**OpType `Conv`**）。
* **1120**：张量 `/model/Mul_7_output_0`，节点 `/model/Mul_7`（**OpType `Mul`**）；
  同性质、量级更大的是 `/model/Mul_11`。

### 4.2 最后一个健康节点/张量？

* **672**：`/model/encoder/stage1.1/block/conv_3x3_act/LeakyRelu_output_0`
  （OpType `LeakyRelu`，\|max\| 24624 = 0.376× 上限，0 个非有限，
  与 fp32 的 24 644.986 只差 0.38%）。
* **1120**：`/model/Sub_output_0`（OpType `Sub`，\|max\| 0.1865，0 个非有限）。
  再往前看，**整个编码器的最后一个健康张量**是
  `/model/encoder/stage4.1/global_rep/global_rep.3/Mul_output_0`（0.176× 上限）。

### 4.3 之前两次混合精度（`fp16_mixed`、`fp16_normfp32`）为什么失败？

**因为它们的"保 fp32 名单"里既没有 `Conv` 也没有 `Mul`，等于什么都没保住。**

具体机制（`run_prec/make_fp16_onnx.py`）：

* `SENSITIVE_OPS = ["ReduceMean","ReduceSum","Sqrt","Div","Softmax","Exp","Log","Mean","Reciprocal","Pow"]`
  —— **不含 `Mul`，也不含 `Conv`**。
  于是 672 的真凶 `Conv /model/encoder/stage2.0/block/conv_3x3/Conv`
  与量级最大的 `Mul(x,x)`（LayerNorm 平方步）**双双留在 fp16**。
  修复实验证明：这两个恰好就是必须提上去的。
* `norm_nodes` 的选取规则是"节点名里含 `norm`"——
  而真正出问题的节点名里根本没有 `norm` 这个词
  （`/model/encoder/stage2.0/block/conv_3x3/Conv`、`/model/Mul_3/7/11` 都不含 `norm`）。

实测后果（672 端到端）：

| 变体 | 异常图非有限 | IoU | 均值 ms | 设备显存 MiB | 引擎体积 |
|---|---|---|---|---|---|
| `fp16_full` | 451 584（全 NaN） | 0.0 | 18.47 | 97.76 | 54 827 524 B |
| `fp16_mixed` | **451 584（全 NaN，一模一样）** | **0.0** | **24.55（更慢）** | 99.05 | 56 356 316 B |
| `fp16_normfp32` | **451 584（全 NaN，一模一样）** | **0.0** | **24.12（更慢）** | 103.36 | 72 626 804 B |
| `fp16_minfix` | **0** | **0.9596** | 20.21 | 108.10 | 55 768 492 B |

`fp16_normfp32` 的引擎体积从 54.8 MB 涨到 72.6 MB，说明确实有一批张量回到了 fp32——
**但回到 fp32 的是"名字里有 norm 的"，不是"真正溢出的"**。
这就是"看起来做了混合精度、实际上没保住关键路径"的典型失败：
既没有修好（NaN 数完全相同），又付出了额外体积与（因为回到 fp32 的算子失去了 fp16 张量核）更多的时间。

### 4.4 672 与 1120 是同一个根因吗？

**是同一类根因，但不是同一个算子。** 必须分开说：

| | 672 | 1120 |
|---|---|---|
| 根因类别 | fp16 动态范围不足（上溢） | **同一类** |
| 触发算子 | `Conv`（encoder stage2.0）+ `Mul`（LayerNorm 平方） | `Mul`（余弦分子乘积） |
| 首个溢出张量 | `stage2.0/conv_3x3/Conv_output_0` | `Mul_7_output_0` |
| 触发位置 | **Student 编码器** | **后处理余弦链** |
| 溢出倍数 | 1.853×（首个）/ 8222×（最大） | 1.144× / 4.771× |
| 破坏路径 | Inf →（Inf×0、Inf−Inf）→ **NaN** → 全图 NaN | Inf →（÷Inf）→ **0** → `1−0` = **1.0** → 过分割 |
| `pred_label` | 1 → **0**（漏检，会报警） | 1 → 1（**不报警**） |

**共同结构**：两个模型共享同一套尾部余弦链（节点名、
输入名 `ReduceSum_4/5`、`ReduceSum_7/8` 完全一致），
差别只在特征幅值——所以 1120 在 `Mul_7/Mul_11` 溢出而 672 连 `Mul_3` 都保不住。
**"平方/乘积型能量量"是这两个模型的共同危险结构**：
`x²` 让动态范围需求翻倍，`Σx²` 让它再乘上元素个数，
`‖a‖²‖b‖²` 让它再乘一次——任何一处都可能把 65504 撞穿。

### 4.5 能否只在 TRT 侧（本仓库）修复？

**能。而且这是推荐路径。** 最小修复只改**实验用的 ONNX 副本**（`reports/trt_fp16_debug/exp_onnx/`）：

* 不修改生产 ONNX（`h:\trans\limr_print_672.onnx`、`h:\trans\limr_aebad_1120.onnx`）；
* 不修改生产 Engine（`reports/trt_precision_profiling/engines/`）；
* 不修改 Teacher/Student 权重（fp16_minfix 里**所有权重仍是 fp16**，见 §1 Q7）；
* 不修改 C++ DLL 的导出 ABI（`lmr_infer_shim.cpp` 的输入/输出契约一字未动，
  `pred_score`/`anomaly_map` 仍是 kFLOAT、`pred_label`/`pred_mask` 仍是 kBOOL）；
* 不改变现有生产推理流程（修复只是换一份 ONNX 去建引擎）；
* 不重新训练、不改训练仓库。

**唯一需要动的 Python 是 `run_prec/make_fp16_onnx.py` 的变体定义**——
它本来就是这个部署仓库里"生成 fp16 ONNX"的脚本，
新增一个 `fp16_minfix` 变体不改变任何既有变体的行为。

### 4.6 是否需要改 PyTorch / ONNX 导出仓库？

**不是必须的**——4.5 的修复已在部署侧闭环。但**建议**（不由本任务执行）：

把 `1 − cos` 这条链改成数值更稳的形式，从源头消除 1e5~1e8 量级的中间量：

1. **先归一化再点积**，而不是"先算范数平方再除"：
   用 `Normalize`/`L2Normalize` 把 a、b 各自归一化到单位向量，
   再做点积。这样中间量永远是 O(1)，不需要 `‖a‖²‖b‖²`（最大 3.1e5）。
2. 若必须保留现形式，则把 `Σx²` 换成 `Σ(x/√n)²` 或对输入先做尺度缩放，
   把 `‖a‖²` 的量级压到 fp16 安全区。
3. `Add_2` 之后如果有 `Clip`，把 `Sub(1−cos)` 的输出先 `Clip(0, 2)`
   再上采样，可以让溢出至少不会在放大后被归一化放大。

**给出精确位置（不是修改，只是定位）**：三个尺度的"范数平方乘积"及其上游平方步，
即 `/model/Mul_3`（输入 `ReduceSum_1`×`ReduceSum_2`）、
`/model/Mul_7`（输入 `ReduceSum_4`×`ReduceSum_5`）、
`/model/Mul_11`（输入 `ReduceSum_7`×`ReduceSum_8`），
以及产生这几个 ReduceSum 的平方步 `/model/Mul_1`/`Mul_2`、`/model/Mul_5`/`Mul_6`、
`/model/Mul_9`/`Mul_10`（三个尺度的点积分别是 `/model/Mul`、`Mul_4`、`Mul_8`）。
这些名字在两个模型的 ONNX 里**都存在且同名**，改动一处即可同时覆盖 672 与 1120。
**注意**：训练仓库不在本工作区、本任务不允许修改它，以上仅为建议。

### 4.7 最小修复涉及哪些算子？

| 模型 | 数量 | 算子构成 |
|---|---|---|
| 672 | **28 个节点** | `Conv`×3（stage2.0/conv_3x3、stage2.0/red_1x1、stage2.1/local_rep.0.0）、`LeakyRelu`×2、LayerNorm 组 ×5（每组 `Mul`+`ReduceMean_2`+`Sqrt`）、attn/ffn 组 ×6（每组 `Mul`+`ReduceMean_2`+`Sqrt`）、`global_rep.2`/`global_rep.3` 的 `Mul`+`ReduceMean_2`、尾部 `Mul_3`/`Mul_7`/`Mul_11`、`Sqrt`/`Sqrt_1`/`Sqrt_2` |
| 1120 | **4 个节点** | `/model/Mul_7`、`/model/Mul_11`、`/model/Sqrt_1`、`/model/Sqrt_2`（**`Mul`×2 + `Sqrt`×2**） |

修复的做法是"把这几个节点的**计算精度**提升到 fp32"（用 Cast 把输入抬到 fp32、
算完再降回 fp16；或直接把这些节点标为 fp32），**权重不动、图结构不动**。

**为什么 `Sqrt` 也要提**：`Sqrt(Inf)` 在这个模型里恰好是 Inf（不是 NaN），
把它留在 fp16 会让 Inf 继续往下传播；提上去之后 `√(74917.24) = 273.71` 是正常有限值。
两个 `Sqrt` 是"最后一道闸"，成本极低（1×140×140 与 1×70×70 个元素），收益是彻底切断 Inf 通路。

### 4.8 是否仍有显著加速？

**有，而且加速比例与修 fp16_full 时的观测值几乎一致**（因为回到 fp32 的元素极少）：

| 模型 | fp32 基线 | fp16_minfix | 提速（均值 / p50） | 显存 |
|---|---|---|---|---|
| 672 | 32.15 ms / 260.13 MiB | 20.21 ms / 108.10 MiB | **1.59× / 1.68×** | **2.41×** |
| 1120 | 86.59 ms / 727.34 MiB | 44.12 ms / 271.56 MiB | **1.96× / 1.97×** | **2.68×** |

* 与"坏的" `fp16_full` 相比，1120 只慢 0.4 ms（43.72 → 44.12），
  672 慢 1.74 ms（18.47 → 20.21）。
* **1120 的结论更强**：只把 4 个节点提到 fp32（权重仍是 fp16），
  就换回 1.96× 提速 + 2.68× 显存，同时把 IoU 从 0.6048 拉回 0.9692。
* **672 的 28 个节点里有 11 个是 LayerNorm 相关的 `Mul`/`ReduceMean`/`Sqrt`**，
  这是它比 1120 多花的代价；若后续能把 LayerNorm 用更稳的形式表达
  （例如先减均值再平方，或直接使用 TRT 的归一化实现），
  这 11 个节点有机会回到 fp16。

---

## 5. 证据边界（明确列出未被证明的部分）

1. **诊断引擎 ≠ 生产引擎**：诊断 ONNX 把中间张量声明成图输出，
   这会**禁止该边界上的算子融合**，因此诊断引擎的**数值**是证据、**耗时**不是。
   本文所有性能数字都来自未改图的生产变体引擎。
2. **ORT-CPU 的 fp16 结果是"舍入抽样"，不是 fp16 逐层执行**。
   本文只用它来证明"转换正确"，从不用它推断 fp16 执行行为。
3. **生产 fp16_full 引擎的 `precision` 字段不可信**：它在 fp32 的
   `*_default_detailed` 引擎里也写着 `FP16`（那只是构建器的 CLI 参数）。
   fp32 身份由**体积 106 MB vs 54 MB** 以及**与 ORT-FP32 逐元素一致**确认。
4. **融合隐藏的节点**：1120 的 `Mul_7/Mul_11/Sqrt_1/Sqrt_2/Div_1/Div_2/Sub_1/Sub_2`
   在生产引擎里被融合成一个 pointwise 区域，Inf 只在寄存器里。
   483 个生产引擎张量名无法与 ONNX 名一一对应（`unmatched_trt_tensors_672.txt`），
   对这些名字本报告**不做任何节点绑定**。
5. **`If` 子图内部未取张量**：三分支的 then/else 里只有 shape 计算节点
   （`Constant`/`Concat`/`Cast`），没有数值通路，把它们提升为图输出
   在语义上不属于"合法模块边界"，故未做。
6. **卷积累加器不可见**：只把"该层输出"作为判据。
7. **`min_positive_val` 钳制的消融未做**（`conversion_audit.md` §6 已如实列出）。
8. **修复 ONNX 里残留了指向已删除 fp16 张量的 `value_info` 条目**，
   不影响 `onnx.checker` 与 shape inference，但属于"应当清理"的残留。
9. **CUDA/TensorRT 相关改动未在产线真机验证**——本文所有实测都在这台开发机
   （RTX 3060 12 GB / CUDA 12.4 / TensorRT 11.1.0.106）上完成，
   **产线机器上的复现仍待确认**。
10. **`fp16_mixed` / `fp16_normfp32` 的 1120 变体未做端到端与性能对照**
    （本任务只在 672 上复现这两条失败路径），该两行在 `fix_experiment.csv` 里标记为"未测"。

---

## 6. 剩余问题与后续建议

1. **把 `fp16_minfix` 接到生产流程前，需要先在产线机器上复现**（§5.9）。
2. **1120 的残留 IoU 0.9692 是否可接受，需要产线判定**——
   本报告只能证明残留不一致 100% 落在误差带内，不能替代产线的验收标准。
3. **672 的 28 个节点可以再压缩**：LayerNorm 那 11 个节点若换成数值更稳的实现，
   有机会回到 fp16。建议的下一个实验：只提 Conv+LeakyRelu+尾部 7 个节点，
   看 NaN 是否也能消掉（若不能，说明 LayerNorm 平方步确实是必需的）。
4. **建议在导出侧把 `1−cos` 改成"先归一化再点积"**（§4.6），
   这是唯一能同时改善两个模型、且不依赖精度提升的根本性改法。
5. **建议给部署流程加一条自动守卫**：
   建引擎时对"幅值可能超 65504 的中间量"做一次 fp32 静态扫描
   （本任务的 `tools/scan_magnitude.py` 可作起点），
   把"图中哪些张量在 fp32 下就超过 65504"变成构建期告警。
   1120 这种"全图无 NaN、label 不变、只是过分割"的失败，
   只靠现有回归指标是抓不住的。
