# FP8 Tensor Core 精度测试 - 文件索引

## 🚀 快速开始

**如果你想立即开始测试，执行：**

```bash
cd /home/kurusu/fp8_test
./run_tests.sh
```

或者手动：

```bash
make simple && make run
```

---

## 📁 文件导航

### 🎯 我该从哪里开始？

| 你的情况 | 推荐阅读 | 时间 |
|---------|---------|------|
| **只想快速运行测试** | [QUICKSTART.md](QUICKSTART.md) | 5分钟 |
| **需要中文详细说明** | [USAGE_CN.md](USAGE_CN.md) | 15分钟 |
| **需要技术深度** | [README.md](README.md) | 20分钟 |
| **只想看项目概览** | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | 10分钟 |

---

## 📚 文档说明

### 快速参考

| 文件 | 语言 | 用途 | 适合人群 |
|-----|------|------|---------|
| **[QUICKSTART.md](QUICKSTART.md)** | 英文 | 5分钟上手指南 | 想快速开始的用户 |
| **[USAGE_CN.md](USAGE_CN.md)** | 中文 | 完整使用说明 | 中文用户，需要详细步骤 |
| **[README.md](README.md)** | 英文 | 技术文档 | 需要理解原理的开发者 |
| **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** | 中文 | 项目总结 | 项目管理者，快速了解全貌 |
| **INDEX.md** | 中英 | 本文件，导航索引 | 第一次接触项目的用户 |

### 文档内容对比

| 内容 | QUICKSTART | USAGE_CN | README | PROJECT_SUMMARY |
|-----|-----------|----------|--------|----------------|
| 快速开始命令 | ✓✓✓ | ✓✓ | ✓ | ✓ |
| 详细使用步骤 | ✓ | ✓✓✓ | ✓✓ | ✓ |
| 测试原理 | ✓ | ✓✓ | ✓✓✓ | ✓ |
| 结果解读 | ✓✓ | ✓✓✓ | ✓✓ | ✓ |
| 故障排查 | ✓ | ✓✓✓ | ✓✓ | - |
| 项目总览 | - | ✓ | ✓ | ✓✓✓ |
| 文件列表 | - | ✓ | ✓ | ✓✓✓ |
| 中文支持 | - | ✓✓✓ | - | ✓✓✓ |

---

## 💻 源代码文件

### 测试程序（选择一个编译）

| 文件 | 说明 | GPU要求 | CUDA要求 | 推荐度 |
|-----|------|---------|----------|--------|
| **fp8_precision_test_simple.cu** | FP32基线测试<br>标准CUDA加法 | **任意CUDA GPU** | 11.0+ | ⭐⭐⭐⭐⭐ |
| **fp8_precision_test_v2.cu** | FP8 Tensor Core<br>使用WMMA API | H100/H800 | 12.0+ | ⭐⭐⭐⭐ |
| **fp8_precision_test.cu** | FP8 Tensor Core<br>使用PTX指令 | H100/H800 | 12.0+ | ⭐⭐⭐ |

**推荐顺序**：
1. 先编译运行 `fp8_precision_test_simple.cu`（适用所有GPU）
2. 如果有H100/H800，再编译 `fp8_precision_test_v2.cu`
3. 如果前两个不工作，尝试 `fp8_precision_test.cu`

---

## 🛠️ 工具和脚本

| 文件 | 用途 | 使用方法 |
|-----|------|---------|
| **Makefile** | 自动化编译 | `make help` 查看所有命令 |
| **run_tests.sh** | 自动化测试脚本 | `./run_tests.sh` |

### Makefile 常用命令

```bash
make help        # 显示所有可用命令
make info        # 查看系统信息
make simple      # 编译基线版本（推荐）
make hopper      # 编译H100/H800版本
make run         # 运行基线测试
make run-v2      # 运行Tensor Core测试
make clean       # 清理编译文件
```

---

## 📖 阅读路径推荐

### 🏃 路径1：快速验证（10分钟）

适合：只想看看测试能否运行

```
1. QUICKSTART.md（阅读"一键运行"部分）
   ↓
2. 执行：./run_tests.sh
   ↓
3. 查看输出结果
```

### 🚶 路径2：理解后使用（30分钟）

适合：想知道原理后再运行

```
1. PROJECT_SUMMARY.md（了解项目目标）
   ↓
2. USAGE_CN.md（详细了解测试原理）
   ↓
3. 执行：make simple && make run
   ↓
4. USAGE_CN.md（结果解读部分）
```

### 🧗 路径3：深度研究（1小时+）

适合：需要修改代码或深入研究

```
1. README.md（完整技术背景）
   ↓
2. 阅读源代码（fp8_precision_test_simple.cu）
   ↓
3. 编译并运行所有版本
   ↓
4. README.md（技术细节部分）
   ↓
5. 修改参数重新测试
```

---

## 🎓 测试原理（1分钟版）

**核心思想**："大数吃小数"

```python
# 伪代码
for K in range(10, 26):
    large = 2^K        # 大数
    small = 1.0        # 小数
    result = large + small
    
    if result == large:  # 小数被"吃掉"了
        print(f"精度在 K={K} 时不足")
        print(f"累加器约有 {K-1} 位尾数精度")
        break
```

**判断标准**：
- K=25 时消失 → **FP32** 累加器（标准行为）
- K=15 时消失 → **FP22** 累加器（证实假设！）

详细原理见：[USAGE_CN.md](USAGE_CN.md) 或 [README.md](README.md)

---

## ❓ 常见问题快速解答

### Q1: 我该用哪个测试程序？

**A:** 先用 `fp8_precision_test_simple.cu`
- ✓ 适用所有GPU
- ✓ 可以作为基线参考
- ✓ 验证测试方法有效性

如果你有H100/H800：
- 再用 `fp8_precision_test_v2.cu`
- 对比两个测试的结果差异

### Q2: 如何判断测试成功？

**A:** 查看输出的 "ANALYSIS" 部分：

```
║  +1 first lost at:     K = 25                                 ║
║  ✓ Standard FP32 behavior confirmed                           ║
```

如果看到类似输出，说明测试成功运行。

### Q3: 编译失败怎么办？

**A:** 查看 [USAGE_CN.md](USAGE_CN.md) 的"故障排查"部分

常见原因：
- CUDA版本不够（需要12.0+用于FP8）
- GPU不支持（简单版本支持所有GPU）

解决：`make simple` 编译基线版本

### Q4: 结果与预期不符？

**A:** 确认：
1. GPU类型（`nvidia-smi`）
2. 使用的测试程序版本
3. 对比文档中的预期结果

详见：[USAGE_CN.md - 结果解读](USAGE_CN.md#结果解读)

---

## 🎯 测试检查清单

### 在H100/H800上的完整验证

- [ ] 检查GPU型号：`nvidia-smi`
- [ ] 检查CUDA版本：`nvcc --version`（需要12.0+）
- [ ] 编译基线版本：`make simple`
- [ ] 运行基线测试：`./fp8_precision_test_simple`
- [ ] 记录基线结果：+1 在 K=? 时消失
- [ ] 编译Tensor Core版本：`make hopper`
- [ ] 运行Tensor Core测试：`./fp8_precision_test_v2`
- [ ] 记录Tensor Core结果：+1 在 K=? 时消失
- [ ] 对比两个结果：
  - [ ] 都是K=24~25 → 使用FP32累加器
  - [ ] Tensor Core是K=14~15 → 证实FP22假设！

---

## 📞 获取帮助

1. **查看文档**：按照上面的阅读路径
2. **运行示例**：`./run_tests.sh` 会自动检测环境
3. **查看日志**：编译或运行时的错误信息
4. **故障排查**：[USAGE_CN.md](USAGE_CN.md) 的故障排查章节

---

## 📝 项目信息

- **创建日期**：2025年12月15日
- **目的**：验证 Hopper Tensor Core FP8 累加器精度
- **状态**：✅ 开发完成，基线测试已验证
- **待办**：在H100/H800上验证Tensor Core版本

---

## 📄 许可

本项目仅用于学术研究和教育目的。

---

**返回顶部**: [🚀 快速开始](#-快速开始)

