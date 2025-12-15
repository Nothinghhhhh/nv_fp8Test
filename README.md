# FP8 Tensor Core 累加器精度验证测试

这是一个用于验证 NVIDIA GPU Tensor Core 在执行 FP8×FP8+FP32 操作时，累加器实际精度的微基准测试（Micro-benchmark）。

## 测试原理：大数吃小数

### 核心思想

利用浮点数运算中的对齐机制：当两个数量级相差很大的浮点数相加时，较小的数需要右移对齐到较大数的指数，如果尾数位数有限，右移过程中低位会被截断丢失。

### 测试公式

```
D = (A × B) + C
```

其中：
- **A, B**: FP8 类型，设置为 1.0，使得 A × B ≈ 1.0
- **C**: FP32 类型，设置为 2^K（K 为变量，从 10 到 25）
- **D**: FP32 类型，存储结果

### 判断逻辑

对于每个 K 值：
1. 执行 D = 1.0 + 2^K
2. 检查 D 是否等于 2^K
3. 如果 D == 2^K，说明 +1 被截断消失了

### 理论预期

| 累加器类型 | 尾数位数 | 精度位数 | +1 消失的 K 值 |
|----------|---------|---------|--------------|
| 标准 FP32 | 23 bits | 24 bits | K ≈ 24 |
| Hopper FP22 | 13 bits | 14 bits | K ≈ 14 |

如果在 K ≈ 14 时 +1 消失，证实了 Hopper 架构使用 FP22 中间格式。

## 环境要求

### 硬件
- **推荐**: NVIDIA H100 或 H800 GPU（Hopper 架构，SM 9.0）
- **兼容**: 支持 FP8 的其他 NVIDIA GPU

### 软件
- CUDA Toolkit 12.0 或更高版本
- GCC 或兼容的 C++ 编译器
- Linux 操作系统（推荐）

## 编译

### 查看系统信息
```bash
make info
```

### 针对 Hopper 架构编译（H100/H800）
```bash
make hopper
# 或直接
make all
```

### 针对其他架构编译
```bash
# Ada Lovelace (RTX 4090, L40S 等)
make ada

# Ampere (A100, RTX 3090 等)
make ampere
```

## 运行测试

### 快速运行
```bash
make run
```

### 手动运行
```bash
./fp8_precision_test_v2
```

## 输出解读

### 示例输出

```
╔════════════════════════════════════════════════════════════════╗
║   FP8 Tensor Core Accumulator Precision Micro-Benchmark       ║
╚════════════════════════════════════════════════════════════════╝

GPU Device: NVIDIA H100
Compute Capability: SM 9.0
✓ Hopper architecture detected - FP8 Tensor Cores available

Running Test 1: Direct Addition (Control Test)
────────────────────────────────────────────────────────────────
K    2^K            D              D == 2^K?    Diff
────────────────────────────────────────────────────────────────
10   1.0e+03        1.0e+03        NO  ✓        +1.000e+00
11   2.0e+03        2.0e+03        NO  ✓        +1.000e+00
12   4.1e+03        4.1e+03        NO  ✓        +1.000e+00
13   8.2e+03        8.2e+03        NO  ✓        +1.000e+00
14   1.6e+04        1.6e+04        YES ✗        +0.000e+00  ← 消失点
15   3.3e+04        3.3e+04        YES ✗        +0.000e+00
...

╔════════════════════════════════════════════════════════════════╗
║                         RESULT                                 ║
╠════════════════════════════════════════════════════════════════╣
║  +1 disappeared at K = 14                                      ║
║  Accumulator mantissa precision: ~13 bits                      ║
║                                                                ║
║  ⚠ This suggests FP22 or reduced-precision accumulator!       ║
╚════════════════════════════════════════════════════════════════╝
```

### 结果含义

| K 消失值 | 推断的累加器格式 | 说明 |
|---------|----------------|------|
| K ≈ 14  | **FP22** | 证实 Hopper 使用中间精度格式 |
| K ≈ 24  | **FP32** | 标准浮点累加器 |
| 其他值   | 未知格式 | 需要进一步分析 |

## 代码结构

### fp8_precision_test_v2.cu（推荐）
- **test_fp8_direct**: 直接测试内核，模拟 Tensor Core 的累加行为
- **test_fp8_wmma**: 使用 CUDA WMMA API 的测试（需要 SM 9.0+）
- **test_fp8_ptx**: 使用 PTX 内联汇编的底层测试

### fp8_precision_test.cu（备选）
- 更接近硬件的 PTX 指令测试
- 直接调用 `mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32`

## 技术细节

### FP8 格式（E4M3）
```
[符号位:1] [指数:4] [尾数:3]
```
- 范围: ±240（最大值）
- 精度: ~3-4 有效十进制位

### FP32 格式
```
[符号位:1] [指数:8] [尾数:23]
```
- 尾数精度: 23 + 1（隐式前导位）= 24 bits

### FP22 假设格式
```
[符号位:1] [指数:8] [尾数:13]
```
- 尾数精度: 13 + 1（隐式前导位）= 14 bits

### 为什么 K ≈ 尾数位数？

当计算 `1.0 + 2^K` 时：
- `2^K` 的尾数全部是隐式的（1.0 × 2^K）
- `1.0` 需要右移 K 位来对齐指数
- 如果 K > 尾数位数，`1.0` 完全移出尾数范围，被截断为 0

## 故障排查

### 编译错误：`cuda_fp8.h: No such file or directory`
- 确保使用 CUDA 12.0+
- 检查 CUDA 安装：`nvcc --version`

### 运行时警告：`SM 8.x detected`
- 你的 GPU 不是 Hopper 架构
- 结果可能不准确，因为 FP8 Tensor Core 是 Hopper 专属特性
- 可以继续运行作为参考，但不能验证 FP22 假设

### 所有 K 值都显示 `NO ✓`
- 累加器精度 > 25 bits
- 或测试代码未正确模拟 Tensor Core 行为

## 参考资料

- [NVIDIA H100 Tensor Core GPU Architecture Whitepaper](https://www.nvidia.com/en-us/data-center/h100/)
- [CUDA C++ Programming Guide - WMMA](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma)
- [PTX ISA - MMA Instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

## 许可证

本代码仅用于学术研究和测试目的。

## 作者

测试设计基于"大数吃小数"的浮点精度验证方法。

