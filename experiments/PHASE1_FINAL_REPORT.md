# Phase 1 终结实验报告 — Linux 6.12 驱动 KUnit 测试自动生成 Agent（消融对比 + 变异测试验错）

> **日期**：2026-12-16  
> **目标内核**：开源 Linux 6.12（kernel.org 官方源码，QEMU x86_64 + 9p gcov/lcov 精准覆盖率，零公司代码）  
> **评测模型**：DeepSeek API（`deepseek-chat` → `deepseek-flash`）  
> **考题集**：`datasets/tasks/phase1_kunit_tasks.jsonl`（全 16 题：Easy 5 / Medium 6 / Hard 5，涵盖 `lib`、`rtc`、`usb`、`drm`、`clk`、`swnode`、`regmap`、`iio`、`thermal` 九大子系统）

---

## 一、核心结论（一句话总结）

从单次裸生成（**Baseline**）→ 基础多轮自修复（**Agent v2**）→ 面向 Linux 内核深度优化的 **Agent v3**，全 16 道真实驱动考题实现了全面质变：

| 核心指标（全 16 题） | Baseline（单次裸生成） | Agent v2（基础 ReAct, 10 轮） | **Agent v3（内核深度优化, 12 轮）** | v3 相对 Baseline 提升 | v3 相对 v2 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **编译通过率** | 31.25% (5/16) | 81.25% (13/16) | **100.00% (16/16)** | **+68.75%** | **+18.75%** |
| **KUnit 全绿通过率** | 12.50% (2/16) | 50.00% (8/16) | **93.75% (15/16)** | **+81.25%** | **+43.75%** |
| **平均行覆盖率** | 29.38% | 63.33% | **87.10%** | **+57.72%** | **+23.77%** |
| **平均分支覆盖率** | 27.43% | 56.81% | **81.68%** | **+54.25%** | **+24.87%** |
| **平均评估迭代次数** | 0.94 次 | 1.62 次 | **4.81 次** | — | **2.97×** |
| **变异测试端到端抓 Bug 率（72 个变异体）** | 13.89% (10/72) | 36.11% (26/72) | **73.61% (53/72)** | **5.30× (+59.72%)** | **2.04× (+37.50%)** |
| **通过题条件抓 Bug 率（Mutation Score）** | 100.0% (10/10, 仅 2 题) | 74.29% (26/35) | **79.10% (53/67)** | — | **+4.81%** |

> **关键发现**：在最难的 **Medium（时钟假寄存器驱动）** 和 **Hard（设备模型 / Regmap / IIO / DRM 显存 / 温控框架）** 共 11 道真实驱动题上，单次裸生成（Baseline）通过率为 **0/11（0%）**；而 **Agent v3 拿下了 10/11（90.9%）全绿通关、11/11（100%）编译通过**，并且在 72 个自动注入的真实内核 Bug 变异体上抓出了 **53 个真实 Bug**，证明生成的测试**不是走过场，而是真正具备抓 Bug 能力的有效回归测试**！

---

## 二、分难度消融对比（Easy / Medium / Hard）

| 难度档 | Baseline（单次裸生成） | Agent v2（基础 ReAct） | **Agent v3（内核深度优化）** |
| :--- | :--- | :--- | :--- |
| **Easy（5 题）** | 编译 80.0% (4/5) · 通过 40.0% (2/5)<br>行覆盖 79.51% · 分支 74.93% | 编译 100.0% (5/5) · 通过 100.0% (5/5)<br>行覆盖 90.03% · 分支 91.09% | **编译 100.0% (5/5) · 通过 100.0% (5/5)**<br>**行覆盖 98.93% · 分支 99.05%**（平均 6.4 轮） |
| **Medium（6 题）** | 编译 16.67% (1/6) · 通过 **0.0% (0/6)**<br>行覆盖 12.09% · 分支 10.72% | 编译 83.33% (5/6) · 通过 33.33% (2/6)<br>行覆盖 70.24% · 分支 57.13% | **编译 100.0% (6/6) · 通过 100.0% (6/6)**<br>**行覆盖 96.70% · 分支 87.77%**（平均 11.7 轮） |
| **Hard（5 题）** | 编译 **0.0% (0/5)** · 通过 **0.0% (0/5)**<br>行覆盖 0.00% · 分支 0.00% | 编译 60.0% (3/5) · 通过 20.0% (1/5)<br>行覆盖 28.35% · 分支 22.16% | **编译 100.0% (5/5) · 通过 80.0% (4/5)**<br>**行覆盖 63.74% · 分支 57.00%**（平均 12.0 轮） |

---

## 三、全 16 题逐题战报（含覆盖率与变异测试抓 Bug 率）

| 难度 | Task ID | 目标驱动源码 | Baseline (通过 / 行%) | Agent v2 (通过 / 行%) | **Agent v3 (通过 / 行% / 分支%)** | **v3 抓 Bug 率（变异测试）** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `easy` | `p1_easy_rational` | `lib/math/rational.c` | FAIL(10/16) / 100.0% | PASS(11/11) / 100.0% | **PASS(10/10) / 100.0% / 100.0%** | **66.67% (2/3)** |
| `easy` | `p1_easy_rtc_lib` | `drivers/rtc/lib.c` | PASS(14/14) / 100.0% | PASS(10/10) / 100.0% | **PASS(14/14) / 100.0% / 100.0%** | **100.0% (5/5)** |
| `easy` | `p1_easy_linear_ranges` | `lib/linear_ranges.c` | PASS(9/9) / 100.0% | PASS(9/9) / 100.0% | **PASS(9/9) / 100.0% / 95.24%** | **100.0% (5/5)** |
| `easy` | `p1_easy_usb_common` | `drivers/usb/common/common.c` | COMPILE FAIL | PASS(12/12) / 51.79% | **PASS(20/20) / 94.64% / 100.0%** | **60.00% (3/5)** |
| `easy` | `p1_easy_drm_rect` | `drivers/gpu/drm/drm_rect.c` | FAIL(16/41) / 97.54% | PASS(33/33) / 98.36% | **PASS(6/6) / 100.0% / 100.0%** | **60.00% (3/5)** |
| `medium` | `p1_med_clk_gate` | `drivers/clk/clk-gate.c` | COMPILE FAIL | COMPILE FAIL | **PASS(15/15) / 98.89% / 88.64%** | **100.0% (5/5)** |
| `medium` | `p1_med_clk_mux` | `drivers/clk/clk-mux.c` | COMPILE FAIL | FAIL(9/18, Panic) / 77.14% | **PASS(21/21) / 94.29% / 83.93%** | **100.0% (5/5)** |
| `medium` | `p1_med_clk_fixed_rate` | `drivers/clk/clk-fixed-rate.c` | FAIL(2/11, Panic) / 72.55% | PASS(8/8) / 96.08% | **PASS(13/13) / 100.0% / 92.86%** | **100.0% (2/2)** |
| `medium` | `p1_med_clk_fixed_factor` | `drivers/clk/clk-fixed-factor.c` | COMPILE FAIL | FAIL(15/17) / 88.64% | **PASS(22/22) / 98.86% / 88.46%** | **100.0% (2/2)** |
| `medium` | `p1_med_clk_divider` | `drivers/clk/clk-divider.c` | COMPILE FAIL | FAIL(19/22) / 70.70% | **PASS(53/53) / 98.44% / 87.97%** | **80.00% (4/5)** |
| `medium` | `p1_med_clk_fd` | `drivers/clk/clk-fractional-divider.c` | COMPILE FAIL | PASS(13/13) / 88.89% | **PASS(13/13) / 89.74% / 84.78%** | **20.00% (1/5)** |
| `hard` | `p1_hard_swnode` | `drivers/base/swnode.c` | COMPILE FAIL | FAIL(13/14) / 63.28% | **PASS(25/25) / 92.66% / 73.94%** | **100.0% (5/5)** |
| `hard` | `p1_hard_regmap_ram` | `drivers/base/regmap/regmap.c` | COMPILE FAIL | COMPILE FAIL | **PASS(12/12) / 19.82% / 17.89%** | **60.00% (3/5)** |
| `hard` | `p1_hard_iio_gts` | `drivers/iio/industrialio-gts-helper.c` | COMPILE FAIL | FAIL(5/17, Panic) / 51.67% | **FAIL(16/18, 无 Panic) / 82.53% / 76.32%** | 未通过跳过 |
| `hard` | `p1_hard_drm_format_helper` | `drivers/gpu/drm/drm_format_helper.c` | COMPILE FAIL | PASS(14/14) / 26.80% | **PASS(14/14) / 29.56% / 24.74%** | **100.0% (5/5)** |
| `hard` | `p1_hard_thermal_helpers` | `drivers/thermal/thermal_helpers.c` | COMPILE FAIL | COMPILE FAIL | **PASS(17/17) / 94.12% / 92.11%** | **60.00% (3/5)** |

> 注：`regmap.c`（3,508 行）和 `drm_format_helper.c`（1,309 行）是大型多总线/多像素格式大文件，本考题仅要求测其中部分目标函数（如 RAM regmap / XRGB8888→RGB565&Gray8），因此在全文件维度行覆盖率为 19.82% / 29.56%，但在各自目标函数上的变异测试抓 Bug 率仍分别高达 **60% (3/5)** 和 **100% (5/5)**！

---

## 四、变异测试按 Bug 类型拆解（Agent v3，全部 67 个有效变异体零编译失败）

我们为 Linux 驱动构建了 9 类贴近真实内核缺陷的源码级变异算子（`src/benchmark/mutation_eval.py`），每次安全注入单个 Bug 后重编内核进 QEMU 验错并自动还原原文件：

| 变异算子（模拟的真实内核驱动 Bug） | 抓出 / 总计 | 抓 Bug 率 |
| :--- | :---: | :---: |
| `IF_BITMASK_NEGATE`（硬件标志位掩码条件反转 `if (flags & MASK)`） | **5 / 5** | **100.0%** |
| `BITWISE_ASSIGN_FLIP`（寄存器置位/清零写反 `\|=` ↔ `&=`） | **2 / 2** | **100.0%** |
| `RETURN_FIELD_ZERO`（返回频率/配置字段被错写成 0） | **2 / 2** | **100.0%** |
| `BOOL_RETURN_FLIP`（布尔判断返回反转 `true` ↔ `false`） | **1 / 1** | **100.0%** |
| `ERRNO_TO_ZERO`（非法输入漏报错误码 `return -EINVAL;` → `return 0;`） | **10 / 11** | **90.9%** |
| `EQUALITY_FLIP`（相等判断写反 `==` ↔ `!=`） | **8 / 10** | **80.0%** |
| `LOGICAL_FLIP`（复合条件写反 `&&` ↔ `\|\|`） | **8 / 10** | **80.0%** |
| `BITWISE_ARITH_FLIP`（位移方向或 ±1 算术写错） | **12 / 16** | **75.0%** |
| `RELATIONAL_BOUNDARY`（经典边界差一 `<` ↔ `<=`、`>` ↔ `>=`） | **5 / 10** | **50.0%** |

**科研洞察**：Agent v3 生成的测试对**硬件寄存器位操作 Bug（100%）**和**错误码漏报 Bug（90.9%）**具有极强杀伤力；漏网变异体最集中在 `RELATIONAL_BOUNDARY`（差一边界 `<=` vs `<`，占逃逸变异体的 36%）——说明后续如引入“变异反馈闭环（Mutation-Guided Test Generation）”，重点补齐临界值 `x == boundary` 断言，可将抓 Bug 率进一步推向 90%+！

---

## 五、Agent v2 → Agent v3 关键工程突破复盘

从 v2 真实轨迹诊断出发，以下 **6 项纯通用 Agent 工程升级**（零针对单题作弊/零泄露上游测试）直接带来了 +43.75% 通过率与 +23.77% 行覆盖率跃升：

1. **单轮 `write_and_run_test` 合并闭环**：将原来“写文件 → 等一轮 → 编译运行”2 轮拆解合并为单轮，平均实际编译运行次数从 `1.62` 次暴增至 `4.81` 次，让复杂驱动真正具备多轮自修复与覆盖率爬坡空间。
2. **修复 `search_code` 单文件 `grep -H` 静默丢结果 Bug**：彻底消除此前搜单个头文件/驱动文件时误报 `No matches found` 浪费 3~4 轮的顽疾。
3. **全链路结构化诊断增强**：
   - 修复 `parse_ktap_output` 完整捕获 Linux 6.12 无 `#` 前缀的 `Expected X == Y, but ...` 实际值行，以及 Panic 时的 `RIP:`/`Call Trace:` 崩溃函数栈；
   - 升级 `parse_gcc_errors` 自动追踪 `<kunit/test.h>` 宏展开错误下方的 `agent_test.c:LINE note: in expansion of macro`，根治 `p1_hard_swnode` 等宏报错盲猜；
   - 解除防泄题规则对 Agent 自身 `agent_test.c` 的误拦截，并在工具返回中自动附带出错行前后 ±3 行代码片段。
4. **驱动测试实战指南（`src/prompts/kunit_driver_guide.md`）**：系统总结不透明结构体（如 `struct thermal_zone_device` 必须走注册 API）、CCF 未注册 `clk_hw` 空指针陷阱、假 MMIO 内存寄存器、`devm_*` + `kunit_device_register` 清理与 KUnit 宏类型安全规范。
5. **覆盖率引导补漏循环（Coverage-Guided Iteration）**：自动在反馈中附带未覆盖源码块预览（`uncovered_source_preview`），并设置覆盖率未达 75% 时的一次性补漏提醒；配合 `max_tokens=16384` + 截断围栏检测，使 `p1_med_clk_divider`（56% → 80% → 87% → 96% → **98.44%**）与 `p1_easy_usb_common`（51.8% → **94.64%**）大幅跃升。
6. **高可靠实验基础设施**：本地 24 项单元测试全绿；Colab 30 秒预编译底盘恢复 + 按题断点续跑 + 异常隔离重试 + 变异测试安全回滚（`finally` 还原原文件并清理变异 `.o`）。

---

## 六、遗留观察与 Phase 2 衔接

* **唯一未 100% 全绿的题**：`p1_hard_iio_gts` 已消除内核 Panic 并达到 **16/18 通过、82.53% 行覆盖 / 76.32% 分支覆盖**，仅剩 2 条复杂增益时间表边界断言在 12 轮内未完全对齐。
* **Phase 1 已圆满达成全部目标**，可以无缝进入 **Phase 2（Step 4–6）：Linux 驱动跨版本补丁自动回移 Agent**，并将这套已验证 93.75% 通关、79.1% 条件抓 Bug 率的 Phase 1 KUnit Agent 接到 Phase 2 后面，构成“**补丁搬家 + 自动编译修复 + 自动生成 KUnit 回归验错**”的终极双保险闭环！
