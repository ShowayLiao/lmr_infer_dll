# Auto Tiling P1–P3 阶段实施与验证报告

- 日期：2026-11-28
- 仓库：`H:\trans\lmr_infer_dll`（基线提交 `ffe5988`，分支 `exp/trt-precision-boundary`）
- 依据计划：[`docs/superpowers/plans/2026-11-28-limr-auto-tiling.md`](../../docs/superpowers/plans/2026-11-28-limr-auto-tiling.md) §4 P1 / §5 P2 / §6 P3
- 范围：只新增 Auto Tiling 的 CPU 规划、GPU 融合前处理 Kernel、GPU 融合拼接 Kernel 及其 CPU reference 测试；**未修改** `lmr_infer` 生产 DLL 的任何源码、导出符号与链接库，未涉及 P4–P8。

## 1. 结论

P1–P3 三项全部实现并在真机（RTX 3060 / sm_86 / CUDA 12.4）编译、运行通过：

| 阶段 | 测试 | 结果 |
|---|---|---|
| P1 CPU 切片规划 | `test_tile_planner` | 295521 项检查，0 失败，PASS |
| P2 融合前处理 Kernel | `test_tile_preprocess` | 216 项检查，0 失败，PASS（与 CPU reference 最大误差 1e-6） |
| P3 融合拼接 Kernel | `test_tile_stitch` | 33 项检查，0 失败，PASS |

生产目标 `lmr_infer`（SHARED）与 `test_limr_dll` 在同一构建目录下仍可正常编译链接，确认新增静态库未污染生产目标。

## 2. 新增文件

| 文件 | 作用 |
|---|---|
| `include/limr/tile_geometry.h` | 切片几何契约：`TileInfo` / `TileAxisSpan` / `TileConfig` 与纯函数坐标数学（步长、数量、原点、有效区、覆盖区间、正反向半像素映射、双线性采样）。`LMR_TILE_HD` 使同一份实现同时用于 GPU Kernel、CPU 规划与 CPU reference。 |
| `include/limr/auto_tiling.h` | `TileStatus`、`TileBatch`、`TilePlan`、`TilePlanner`（含规划缓存 API）。 |
| `src/limr/auto_tiling.cpp` | P1 规划实现：合法性检查、轴步长/数量/均匀端点坐标、有效区与 Padding、覆盖区间预计算、分批、规划缓存。 |
| `include/limr/tile_kernels.h` | 三个 Kernel 的 C++ 启动函数声明（不暴露 `__global__` 符号，便于 CPU 侧链接）。 |
| `src/kernels/tile_preprocess.cu` | P2 融合前处理 Kernel：`[B,3,M,M]` NCHW 直写，HWC→NCHW、双线性 Resize、边缘复制 Padding、×1/255 一次完成，无中间切片图。 |
| `src/kernels/tile_stitch.cu` | P3 融合拼接 Kernel：输出像素驱动 gather、反向插值、仅有效区参与、跨批 Max Fusion、非有限值传播；另有融合 Buffer 填充与非有限值计数 Kernel。 |
| `test/tile_reference.h` | 仅测试用 CPU reference（与 Kernel 共用 `tile_geometry.h`）。 |
| `test/test_tile_planner.cpp` | P1 验收表、覆盖率、首尾对齐、重叠约束、无重复坐标、分批、随机 400 例、极端尺寸、非法输入、规划缓存。 |
| `test/test_tile_preprocess.cpp` | P2 与 CPU reference 逐元素比对、多批、Padding、非连续 pitch、BGR 通道序、耗时与 launch 次数。 |
| `test/test_tile_stitch.cpp` | P3 单切片恒等、多批拼接、重叠取最大、Padding 排除、批次顺序无关、连续帧不残留、NaN/Inf 检出、窄峰衰减量化。 |

修改文件仅 `CMakeLists.txt`（文末追加 `lmr_tiling` 静态库与三个测试 EXE，见 §3）。

## 3. 构建

```
cmake -S H:\trans\lmr_infer_dll -B <可写构建目录> -G "Visual Studio 17 2022" -A x64 ^
      -DTRT_DIR=C:/deps/TensorRT-11.1.0.106
cmake --build <构建目录> --config Release --target test_tile_planner test_tile_preprocess test_tile_stitch
```

`CMakeLists.txt` 追加内容：
- `add_library(lmr_tiling STATIC src/limr/auto_tiling.cpp src/kernels/tile_preprocess.cu src/kernels/tile_stitch.cu)`，仅链接 `cudart`，`CUDA_ARCHITECTURES 86`；
- `foreach` 生成 `test_tile_planner` / `test_tile_preprocess` / `test_tile_stitch` 三个 EXE；
- **为 CUDA 编译补 `-Xcompiler "/utf-8"`**：中文 Windows 下 nvcc 默认按代码页 936 解析源文件，UTF-8 中文注释末尾字节会被当作 GBK 双字节前导码吞掉换行，使紧随的 `struct` 声明被并入注释，产生 `expected a declaration` 等连锁报错；工程顶层 `/utf-8` 只作用于 cl.exe 宿主编译，故需单独给 nvcc 的 host 阶段补上。此问题已实测复现并修复，不影响生产目标。

## 4. 几何契约（三处实现共用）

- 坐标映射均为 half-pixel：前向 `t = (m + 0.5) * T / M - 0.5`，反向 `m = (t + 0.5) * M / T - 0.5`，`t` 先 clamp 到 `[0, T-1]`，反向再 clamp 到 `[0, M-1]`。
- 轴步长 `S = floor(T * (1 - r))`（ppm 整数运算，避免浮点漂移导致切片数变化）；数量 `count = length <= T ? 1 : ceil((length - T) / S) + 1`；位置 `p_i = round(i * (length - T) / (count - 1))`（int64），首片=0、末片=`length - T`。
- 图像小于切片时切片居中（`origin = floor((length - T) / 2)`，可为负），有效区=切片与图像交集，`pad_left/pad_top = 有效区起点 - 切片原点`；越界采样 clamp 到图像边界即边缘复制 Padding，不分配 padded image。
- 覆盖区间在 CPU 规划阶段预计算（`cover_x/cover_y`，闭开区间），P3 每个输出像素只遍历覆盖自己的切片，且在 batch 内通过 `tile_id % cols / cols` 快速判定，避免每像素全片扫描与浮点 atomicMax。
- P3 采样前将 tile-local 坐标 clamp 到 `[pad_left, pad_left + valid - 1]`，保证 Padding 无效区不会被写入全图结果。

## 5. 测试结果

环境：`NVIDIA GeForce RTX 3060`（12288 MiB，sm_86），CUDA 12.4，Release。

### P1（`test_tile_planner`）

```
    224x224   tile=224 ppm=250000 -> cols= 1 rows= 1 tiles=  1 batches= 1
    300x2000  tile=300 ppm=180000 -> cols= 1 rows= 8 tiles=  8 batches= 1
    300x2000  tile=300 ppm=250000 -> cols= 1 rows= 9 tiles=  9 batches= 1
    300x2000  tile=224 ppm=285714 -> cols= 2 rows=13 tiles= 26 batches= 1
    224x4000  tile=224 ppm=285714 -> cols= 1 rows=25 tiles= 25 batches= 1
    180x200   tile=224 ppm=250000 -> cols= 1 rows= 1 tiles=  1 batches= 1
    300x2000  tile=300 ppm= 50000 -> cols= 1 rows= 7 tiles=  7 batches= 1
    300x2000  tile=300 ppm=350000 -> cols= 1 rows=10 tiles= 10 batches= 1
    300x2000  tile=400 ppm=250000 -> cols= 1 rows= 7 tiles=  7 batches= 1
random plans validated: 400
checks=295521 failures=0
PASS: test_tile_planner
```

每个用例同时校验（逐像素）：覆盖率 100%、覆盖区间与暴力解一致、首尾对齐、实际步长 ≤ 允许步长（重叠满足最低比例）、无重复坐标、有效区/Padding 自洽、分批连续且单批 ≤ `max_batch`。随机用例 400 组（尺寸 1–300、切片 16–315、重叠 0–85%），极端尺寸含 `1x1`、`1x10000`、`10000x1`、`32768x1`，非法输入 10 例（尺寸/切片/model/重叠/批大小/总量超限）均返回对应 `TileStatus`。

### P2（`test_tile_preprocess`）

```
device: NVIDIA GeForce RTX 3060 (sm_86)
  224x224 tile=224 (=model, no resize)       tiles= 1 batches= 1 launches= 1 pitch_pad= 0 kernel=0.281 ms max|d|=0.00e+00
  672x448 tile=224 (=model, no resize)       tiles=12 batches= 3 launches= 3 pitch_pad= 3 kernel=0.148 ms max|d|=0.00e+00
  300x2000 tile=300 ->224 (9 tiles)          tiles= 9 batches= 3 launches= 3 pitch_pad= 0 kernel=0.036 ms max|d|=1.00e-06
  300x2000 tile=224 ->224 (26 tiles)         tiles=26 batches= 4 launches= 4 pitch_pad= 5 kernel=0.071 ms max|d|=1.00e-06
  800x800 tile=400 ->224 (9 tiles)           tiles= 9 batches= 1 launches= 1 pitch_pad= 0 kernel=0.032 ms max|d|=1.00e-06
  180x200 tile=224 (padding, centered)       tiles= 1 batches= 1 launches= 1 pitch_pad= 0 kernel=0.034 ms max|d|=1.00e-06
  90x2000 tile=224 (padding X only)          tiles=12 batches= 3 launches= 3 pitch_pad= 2 kernel=0.036 ms max|d|=1.00e-06
  pitch vs compact layout                    identical=yes
  BGR channel order preserved                ok
checks=216 failures=0
PASS: test_tile_preprocess
```

- 每批只发一次 Kernel（`launches == batches`），无中间切片图像、无 Stack、无额外 D2D；输出直接写 TensorRT 输入 Binding，临时显存为 0。
- `pitch_pad` 为测试中故意给行尾加的对齐填充字节数，与紧凑布局逐位一致。
- `T == M` 时走无插值快路径，与 CPU reference 误差 0。
- 通道保持调用方给定的 BGR 顺序（未擅自换序）；归一化只做 ×1/255，ImageNet mean/std 仍由 ONNX 内部执行。

### P3（`test_tile_stitch`）

```
  identity (224->224)                        exact=yes
  300x2000 tile=300 -> fused                 tiles=9 batches=3
  overlap max fusion                         3x3 overlap=150px
  batch order independence                   identical=yes
  frame reset fills sentinel                 clean=yes
  consecutive frame isolation                identical=yes
  non-finite detection                       nan=9 inf=9
  narrow peak 224->300                       max=0.762717 attenuation=23.7%
checks=33 failures=0
PASS: test_tile_stitch
```

- 多切片、多批次结果与 CPU reference 逐元素一致（容差 0）；重叠区保留最大值（常量图独立期望值验证）；四片交界包含在 3x3/16 片用例内。
- 批次顺序与批内顺序反转后结果逐位一致。
- 每帧开始必须显式调用 `launchFillFloat` 重置融合 Buffer：测试先验证填充后全图等于哨兵值，再验证"跑完 A 帧后重置再跑 B 帧"与"单独跑 B 帧"逐位一致（连续帧无残留）。
- 输入子图含 NaN/Inf 时，融合结果对应位置为 NaN（`CUDART_NAN_F` 传播），上层可用 `launchCountNonFinite` 得到非有限像素数并整帧判失败。
- **窄小异常峰值衰减量化**：224→300 反向插值下单点峰值从 1.0 衰减到 0.762717（-23.7%），确认 Max Fusion 不能消除反向插值造成的窄峰衰减，后续精度实验需把该效应纳入观察项。

## 6. 已验证 / 未验证

已验证：
- P1 规划在真机 CPU 上满足计划 §4 全部验收数表与约束，随机/极端/非法输入均有覆盖。
- P2 / P3 Kernel 在 RTX 3060 上编译运行，与共用同一几何头的 CPU reference 一致；P2 无临时显存。
- 新增静态库不影响 `lmr_infer` 生产 DLL 目标编译。

未验证（本阶段范围外）：
- 未接入 TensorRT Engine、未做动态 batch 实机验证（P4）。
- 未与真实 ONNX/Engine 的 anomaly_map 数值对比，未做真实工业图精度实验（P7/P8）。
- 未评估整帧（含 H2D、推理、D2H、全图阈值）端到端延迟与峰值显存（P8）。
- 拼接 Kernel 目前按"每个 batch 一次 launch"实现，多 batch 的 GPU 侧流水与 Context 复用需在 P4/P5 联调。

## 7. 已知限制与后续注意

1. **nxcc 编码**：新增 `.cu` / 被 `.cu` 包含的头文件必须保持 UTF-8 + `-Xcompiler "/utf-8"`，否则中文注释会导致编译失败（已修复并记录在 `CMakeLists.txt` 注释）。
2. **接缝**：本阶段只排除 Padding 无效区，未做接缝硬裁剪或加权融合（符合计划 §2 决策）；接缝 ±16 网络像素的边界效应需在 P8 精度实验中量化。
3. **score 语义**：`full_score = max(tile_scores)` 与 Mask 由融合异常图重新生成，属 P5 范围，本阶段未实现。
4. **构建目录**：仓库内 `build/` 目录对本会话进程不可写，验证构建放在仓库外可写目录，不污染仓库。

## 8. 原始日志

同目录：`auto_tiling_p1_p3_test_tile_planner.log`、`auto_tiling_p1_p3_test_tile_preprocess.log`、`auto_tiling_p1_p3_test_tile_stitch.log`。
