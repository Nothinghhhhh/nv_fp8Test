# 使用说明 - FP8 Tensor Core 累加器精度测试

## 目录

1. [项目概述](#项目概述)
2. [测试原理](#测试原理)
3. [文件说明](#文件说明)
4. [使用步骤](#使用步骤)
5. [在H100/H800上的完整测试](#在h100h800上的完整测试)
6. [结果解读](#结果解读)
7. [故障排查](#故障排查)

## 项目概述

本项目提供了一组微基准测试程序，用于验证 NVIDIA GPU Tensor Core 在执行 `FP8 × FP8 + FP32` 操作时，累加器的实际精度。

**核心问题**：Hopper 架构的 Tensor Core 在处理 FP8 矩阵乘法时，是否使用中间精度格式（如 FP22）进行累加，而非标准的 FP32？

## 测试原理

### "大数吃小数"方法

```
D = (A × B) + C
```

- 当 `C = 2^K` 很大时，加上 `A × B = 1.0` 需要对齐尾数
- 如果 `K` 超过累加器的尾数位数，`+1` 会被移位截断
- 通过找到 `+1` 开始消失的临界 `K` 值，可以推断累加器的精度

### 理论预期

| 格式 | 尾数位 | 隐藏位 | 总精度 | 临界K |
|-----|--------|--------|--------|-------|
| FP32 | 23 | +1 | 24 | K=24~25 |
| FP22 | 13 | +1 | 14 | K=14~15 |
| FP16 | 10 | +1 | 11 | K=11~12 |

## 文件说明

### 核心测试程序

| 文件 | 说明 | GPU要求 | CUDA要求 |
|-----|------|---------|----------|
| **fp8_precision_test_simple.cu** | ✓ **推荐起点**<br>标准FP32基线测试 | 任意CUDA GPU | 11.0+ |
| **fp8_precision_test_v2.cu** | FP8 Tensor Core测试<br>使用WMMA API | H100/H800 | 12.0+ |
| **fp8_precision_test.cu** | FP8 Tensor Core测试<br>使用PTX指令 | H100/H800 | 12.0+ |

### 辅助文件

- `Makefile` - 编译脚本
- `README.md` - 完整技术文档（英文）
- `QUICKSTART.md` - 快速开始指南（英文）
- `USAGE_CN.md` - 本文件（中文使用说明）

## 使用步骤

### 步骤 1：检查环境

```bash
# 进入项目目录
cd /home/kurusu/fp8_test

# 查看GPU和CUDA信息
make info
```

预期输出示例：
```
CUDA Compiler: /usr/local/cuda/bin/nvcc
CUDA Version: 12.3
Target Architecture: sm_90
NVIDIA H100, 9.0
```

### 步骤 2：编译程序

#### 选项 A：基线测试（所有GPU）

```bash
make simple
```

这会编译 `fp8_precision_test_simple`，它：
- ✓ 在任何支持CUDA的GPU上运行
- ✓ 测试标准FP32加法行为
- ✓ 作为对照基线

#### 选项 B：H100/H800 完整测试

```bash
make hopper
# 或
make all
```

这会编译所有程序，包括使用FP8 Tensor Core的版本。

**注意**：需要 CUDA 12.0+ 和 Hopper GPU。

### 步骤 3：运行测试

#### 基线测试

```bash
./fp8_precision_test_simple
# 或
make run
```

#### H100/H800 Tensor Core 测试

```bash
./fp8_precision_test_v2
# 或
make run-v2
```

### 步骤 4：解读结果

查看输出中的 "ANALYSIS" 部分：

```
╔════════════════════════════════════════════════════════════════╗
║                        ANALYSIS                                ║
╠════════════════════════════════════════════════════════════════╣
║  +1 last preserved at: K = 24                                 ║
║  +1 first lost at:     K = 25                                 ║
║  Mantissa precision:   ~24 bits                               ║
║                                                                ║
║  ✓ Standard FP32 behavior confirmed                           ║
╚════════════════════════════════════════════════════════════════╝
```

**关键判断**：
- **K=25 时消失** → 标准 FP32 累加器（24位精度）✓
- **K=15 时消失** → FP22 累加器（14位精度）⚠
- 其他值 → 非标准格式 ?

## 在H100/H800上的完整测试

### 前置条件

1. **硬件**：NVIDIA H100 或 H800 GPU
2. **软件**：CUDA Toolkit 12.0 或更高版本
3. **驱动**：支持 Hopper 架构的 NVIDIA 驱动

### 测试流程

```bash
# 1. 验证环境
nvidia-smi
nvcc --version

# 2. 编译所有程序
cd /home/kurusu/fp8_test
make hopper

# 3. 先运行基线测试（应该显示 K=24/25）
echo "=== Baseline FP32 Test ==="
./fp8_precision_test_simple

# 4. 运行 Tensor Core 测试
echo -e "\n=== Tensor Core FP8 Test ==="
./fp8_precision_test_v2

# 5. 可选：运行PTX版本
echo -e "\n=== PTX Instruction Test ==="
./fp8_precision_test
```

### 预期对比

#### 如果使用标准 FP32

```
Baseline Test:  +1 lost at K = 25  → FP32 ✓
Tensor Core:    +1 lost at K = 25  → FP32 ✓
结论：Tensor Core 使用完整 FP32 累加
```

#### 如果使用 FP22（待验证）

```
Baseline Test:  +1 lost at K = 25  → FP32 ✓
Tensor Core:    +1 lost at K = 15  → FP22 ⚠
结论：Tensor Core 使用中间精度 FP22 累加！
```

## 结果解读

### 详细输出分析

测试会输出一个表格，显示每个 K 值的结果：

```
K    2^K            D              Lost?   Difference
═══════════════════════════════════════════════════════
10   1.024e+03      1.025e+03      NO  ✓   +1.000e+00
...
13   8.192e+03      8.193e+03      NO  ✓   +1.000e+00
14   1.638e+04      1.639e+04      NO  ✓   +1.000e+00  ← 如果这里是 YES，说明 FP22
...
23   8.389e+06      8.389e+06      NO  ✓   +1.000e+00
24   1.678e+07      1.678e+07      NO  ✓   +1.000e+00
25   3.355e+07      3.355e+07      YES ✗   +0.000e+00  ← 标准 FP32 应该在这里
```

### 二进制位分析

在关键点（K=14 和 K=24），程序会显示浮点数的二进制表示：

```
Detailed analysis at K=24:
2^K = 1.677722e+07
  Binary: 0 10010111 00000000000000000000000
  Sign: 0, Exponent: 151 (bias 127), Mantissa: 0x000000
  Actual exponent: 24
```

这帮助你理解为什么在特定K值时精度丢失。

### 多次累加测试

程序还会测试多次累加（加10次1.0）：

```
K    2^K            Result         Expected    Got N
═══════════════════════════════════════════════════════
23   8.389e+06      8.389e+06     8.389e+06    10/10 ✓
24   1.678e+07      1.678e+07     1.678e+07     1/10 ⚠
25   3.355e+07      3.355e+07     3.355e+07     0/10 ✗
```

这显示了累加误差的累积效应。

## 故障排查

### 问题1：编译错误 - cuda_fp8.h not found

```
fp8_precision_test_v2.cu:2:10: fatal error: cuda_fp8.h: No such file or directory
```

**原因**：CUDA 版本 < 12.0

**解决**：
```bash
# 方案A：升级CUDA到12.0+
sudo apt-get install cuda-toolkit-12-0

# 方案B：只使用简单版本
make simple
./fp8_precision_test_simple
```

### 问题2：运行时警告 - requires Hopper architecture

```
⚠ WARNING: This test requires Hopper (SM 9.0+) or newer
  Your GPU is SM 8.9. FP8 Tensor Core operations may not be supported.
```

**原因**：你的GPU不是H100/H800

**说明**：
- 简单版本仍然有用，可以验证标准FP32行为
- 要测试真实的FP8 Tensor Core，必须使用Hopper GPU

### 问题3：所有K值都显示 NO（+1从未消失）

**可能原因**：
1. 测试范围不够（K只到25）→ 增加上限到40
2. 累加器使用了更高精度（如FP64）
3. 编译优化改变了行为

**调试步骤**：
```bash
# 禁用优化重新编译
nvcc -arch=sm_90 -O0 -g -o test_debug fp8_precision_test_simple.cu

# 运行并查看详细输出
./test_debug
```

### 问题4：结果不稳定/每次运行不同

**可能原因**：
1. 浮点运算顺序不确定
2. GPU上有其他程序干扰

**解决**：
```bash
# 设置GPU为独占模式
sudo nvidia-smi -c EXCLUSIVE_PROCESS

# 运行多次取平均
for i in {1..10}; do
  echo "Run $i:"
  ./fp8_precision_test_v2 | grep "first lost at"
done
```

## 高级用法

### 修改测试参数

编辑源文件中的参数：

```cpp
// 修改K的范围
for (int K = 10; K <= 30; K++) {  // 改为10到30

// 修改多次累加的次数
int num_additions = 100;  // 改为100次

// 修改测试矩阵大小（在v2版本中）
// 在test_fp8_wmma kernel中调整fragment尺寸
```

重新编译：
```bash
make clean && make all
```

### 批量测试

创建脚本 `run_tests.sh`：

```bash
#!/bin/bash
echo "Date: $(date)" > results.txt
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> results.txt
echo "" >> results.txt

echo "=== Simple Test ===" >> results.txt
./fp8_precision_test_simple >> results.txt 2>&1

echo -e "\n=== Tensor Core Test ===" >> results.txt
./fp8_precision_test_v2 >> results.txt 2>&1

cat results.txt
```

运行：
```bash
chmod +x run_tests.sh
./run_tests.sh
```

## 引用和参考

如果这个测试对你的研究有帮助，请参考以下资源：

1. **NVIDIA H100 白皮书**  
   https://www.nvidia.com/en-us/data-center/h100/

2. **CUDA C++ 编程指南 - WMMA**  
   https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma

3. **PTX ISA 文档 - MMA 指令**  
   https://docs.nvidia.com/cuda/parallel-thread-execution/index.html

## 贡献

如果你发现问题或有改进建议，欢迎：
- 修改代码并测试
- 记录你的发现
- 分享测试结果（特别是在H100/H800上的结果）

## 许可

本代码仅用于学术研究和教育目的。

