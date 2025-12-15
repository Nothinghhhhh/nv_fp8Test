# ⚡ 从这里开始

## 最快的方式（30秒）

```bash
cd /home/kurusu/fp8_test
./run_tests.sh
```

**就这么简单！** 脚本会自动检测你的GPU，编译合适的程序，并运行测试。

---

## 或者手动运行（1分钟）

```bash
# 1. 编译基线测试（适用任何CUDA GPU）
make simple

# 2. 运行测试
./fp8_precision_test_simple

# 3. 查看结果中的 "ANALYSIS" 部分
```

---

## 我会看到什么？

测试会输出一个表格，显示不同K值下 `1.0 + 2^K` 的结果：

```
K    2^K            D              Lost?   
──────────────────────────────────────────
10   1.024e+03      1.025e+03      NO  ✓   
...
24   1.678e+07      1.678e+07      NO  ✓   
25   3.355e+07      3.355e+07      YES ✗   ← +1 在这里消失
```

最后会显示分析结果：

```
╔════════════════════════════════════════╗
║  +1 first lost at:     K = 25         ║
║  ✓ Standard FP32 behavior confirmed   ║
╚════════════════════════════════════════╝
```

---

## 结果意味着什么？

| +1 消失的K值 | 累加器类型 | 说明 |
|------------|----------|------|
| **K ≈ 25** | FP32 | 标准浮点累加器（24位精度）✓ |
| **K ≈ 15** | FP22 | 中间精度累加器（14位精度）⚠ |

**在H100/H800上**：
- 如果基线测试显示K=25，Tensor Core测试显示K=15
- **就证实了Hopper使用FP22中间格式！**

---

## 下一步

### 如果你有H100/H800 GPU：

```bash
# 编译Tensor Core版本
make hopper

# 运行Tensor Core测试
./fp8_precision_test_v2
```

然后对比两个测试的结果！

### 想了解更多？

- 📖 **中文用户**：读 [USAGE_CN.md](USAGE_CN.md)
- 📖 **English**：读 [QUICKSTART.md](QUICKSTART.md)
- 📑 **查看所有文档**：读 [INDEX.md](INDEX.md)
- 📊 **项目概览**：读 [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

### 遇到问题？

```bash
# 查看帮助
make help

# 查看系统信息
make info
```

或查看 [USAGE_CN.md](USAGE_CN.md) 的故障排查部分。

---

## 这个测试做什么的？

**用一句话**：通过"大数吃小数"原理，检测GPU累加器的精度位数。

**测试公式**：`D = 1.0 + 2^K`

- 当K很大时，2^K 是"大数"，1.0 是"小数"
- 如果累加器精度不够，1.0 会被"吃掉"（截断）
- 通过找到1.0开始消失的K值，推断累加器的精度

**为什么重要**？
- Hopper GPU可能在FP8运算中使用中间精度（FP22）
- 这会影响AI训练和推理的精度
- 本测试可以验证这个假设

---

## 文件清单

```
fp8_precision_test_simple     ← 编译好的基线测试
fp8_precision_test_simple.cu  ← 基线测试源码
fp8_precision_test_v2.cu      ← Tensor Core测试源码
run_tests.sh                  ← 自动化测试脚本
Makefile                      ← 编译工具
START_HERE.md                 ← 你在这里！
INDEX.md                      ← 完整文件导航
USAGE_CN.md                   ← 中文详细说明
QUICKSTART.md                 ← 英文快速指南
README.md                     ← 英文技术文档
PROJECT_SUMMARY.md            ← 项目总结
```

---

**准备好了吗？开始测试吧！** 🚀

```bash
./run_tests.sh
```

