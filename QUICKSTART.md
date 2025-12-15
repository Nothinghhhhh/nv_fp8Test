# 快速开始指南

## 一键运行（推荐）

```bash
# 编译并运行简单版本（适用于任何CUDA GPU）
make simple && make run
```

## 分步说明

### 1. 检查环境

```bash
make info
```

预期输出示例：
```
CUDA Compiler: /usr/local/cuda/bin/nvcc
CUDA Version: 12.3
Target Architecture: sm_90
NVIDIA H100, 9.0
```

### 2. 编译程序

**选项 A：通用版本（推荐开始）**
```bash
make simple
```
- ✓ 适用于任何 CUDA-capable GPU
- ✓ 测试标准 FP32 加法精度
- ✓ 作为基线参考

**选项 B：Hopper 专用版本**
```bash
make hopper
# 或
make all
```
- ⚠ 需要 H100/H800 GPU
- ⚠ 需要 CUDA 12.0+
- ✓ 测试 FP8 Tensor Core 实际行为

**选项 C：其他架构**
```bash
make ada      # RTX 4090, L40S 等
make ampere   # A100, RTX 3090 等
```

### 3. 运行测试

```bash
# 运行简单版本
./fp8_precision_test_simple

# 或使用 make
make run
```

### 4. 解读结果

#### 预期输出（FP32 标准行为）

```
K    2^K            D              Lost?   Difference
═══════════════════════════════════════════════════════
10   1.024e+03      1.025e+03      NO  ✓   +1.000e+00
...
23   8.388e+06      8.389e+06      NO  ✓   +1.000e+00
24   1.678e+07      1.678e+07      YES ✗   +0.000e+00  ← Critical point
25   3.355e+07      3.355e+07      YES ✗   +0.000e+00

╔════════════════════════════════════════════════════════╗
║  +1 last preserved at: K = 23                          ║
║  +1 first lost at:     K = 24                          ║
║  ✓ Standard FP32 behavior confirmed                    ║
╚════════════════════════════════════════════════════════╝
```

**关键点**：
- 如果在 **K=24** 处 +1 消失 → **标准 FP32** 累加器（24-bit 精度）
- 如果在 **K=14** 处 +1 消失 → **FP22** 累加器（14-bit 精度）

#### H100 预期结果（如果使用 FP22）

如果 Hopper 的 Tensor Core 确实使用 FP22 内部格式：

```
K    2^K            D              Lost?   Difference
═══════════════════════════════════════════════════════
10   1.024e+03      1.025e+03      NO  ✓   +1.000e+00
11   2.048e+03      2.049e+03      NO  ✓   +1.000e+00
12   4.096e+03      4.097e+03      NO  ✓   +1.000e+00
13   8.192e+03      8.193e+03      NO  ✓   +1.000e+00
14   1.638e+04      1.638e+04      YES ✗   +0.000e+00  ← Critical point!
15   3.277e+04      3.277e+04      YES ✗   +0.000e+00

╔════════════════════════════════════════════════════════╗
║  +1 first lost at:     K = 14                          ║
║  ⚠ FP22-like behavior detected!                        ║
║    (13-bit mantissa + 1 implicit = 14-bit precision)   ║
╚════════════════════════════════════════════════════════╝
```

## 常见问题

### Q1: 编译失败 - "cuda_fp8.h: No such file"
**A:** 你需要 CUDA 12.0+ 才能使用 FP8 类型。
```bash
nvcc --version  # 检查版本
# 如果版本 < 12.0，只能运行简单版本：
make simple && ./fp8_precision_test_simple
```

### Q2: 运行时警告 - "requires Hopper architecture"
**A:** 你的 GPU 不是 H100/H800。简单版本仍然有用：
- ✓ 验证 FP32 标准行为（应该在 K=24）
- ✓ 作为参考基线
- ✗ 无法测试真实的 FP8 Tensor Core

### Q3: 所有测试都显示 "NO ✓"（+1 从未消失）
**A:** 可能的原因：
1. 测试范围不够（增加 K 的上限）
2. GPU 使用了更高精度的累加器
3. 代码逻辑错误

### Q4: 如何测试真实的 Tensor Core？
**A:** 在 H100/H800 上：
```bash
make hopper
./fp8_precision_test_v2
```

该版本尝试使用：
- WMMA API 调用 Tensor Core
- PTX mma 指令直接操作

## 验证步骤总结

### 在任何 GPU 上（基线测试）

```bash
make simple && make run
```

预期：+1 在 **K=24** 时消失（FP32 标准）

### 在 H100/H800 上（目标测试）

```bash
make hopper && make run-v2
```

预期（如果论文正确）：+1 在 **K=14** 时消失（FP22）

## 下一步

如果你的测试结果显示 K=14 而不是 K=24：
1. ✓ **证实了 FP22 假设**
2. 记录完整的输出
3. 尝试不同的矩阵大小
4. 测试不同的 FP8 格式（E4M3 vs E5M2）

## 文件说明

| 文件 | 用途 | GPU 要求 |
|------|------|---------|
| `fp8_precision_test_simple.cu` | 基线测试（FP32） | 任何 CUDA GPU |
| `fp8_precision_test_v2.cu` | Tensor Core 测试 | H100/H800 |
| `fp8_precision_test.cu` | PTX 指令测试 | H100/H800 |

## 技术支持

如果遇到问题：
1. 查看 `README.md` 了解详细原理
2. 运行 `make info` 检查环境
3. 查看编译器输出的错误信息

