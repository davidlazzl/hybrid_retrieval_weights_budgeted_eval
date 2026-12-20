# AdCalib · 更换广告召回方式后，点击率预估还准吗？

在同一批模拟请求上替换双塔与自回归广告召回，固定排序器，比较原始点击率、全局校准与分组校准。还可用独立的真实曝光 CSV 做校准诊断。

**5 轮合成实验**中，自回归召回的低曝光组平均 ECE 从 0.09593 降至 0.02182，双塔分组校准后为 0.01913。自回归模型的整体 ECE 则以全局校准更低（0.01253 对 0.01351）。按曝光分组改善了目标群体，整体误差未必最低。

[候选预算与偏好变化实验](adcalib/sweep.md)覆盖 8 种组合，包括两种召回都返回整个广告目录时的负对照。

![各策略在低曝光组的 ECE，越低越好](adcalib/results/synthetic.svg)

[实验设计与输入格式](adcalib/README.md) · [逐种子结果](adcalib/results/synthetic.json) · [测试](adcalib/tests/)

## 快速开始

使用 Python 3.10 或更高版本。在仓库根目录运行以下命令，默认采用合成数据。

```bash
cd adcalib
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B run.py --seed 42 --output result.json
python -B benchmark.py --check
```

## 原有命令行工具

以下工具保留原接口，请从仓库根目录运行。

## hybrid_retrieval_weights_budgeted_eval

（搜索推荐广告场景）混合检索的权重调节的噪声会不会盖住真实差异？用检索与排序质量比较噪声幅度与效应幅度。

### 要回答的问题

- 子问题：混合检索的权重调节
- 提问角度：noise
- 测量方式：检索与排序质量（指标字段 `marginal_gain`，单位 比例）
- 实验协议：预算内评测 —— 在给定预算内挑选评测样本，报告预算消耗与覆盖程度
- 重点排查的失败模式：评测泄漏

### 快速开始

仅依赖 Python 标准库。

```bash
python hybrid_retrieval_weights_budgeted_eval.py --help
python hybrid_retrieval_weights_budgeted_eval.py --input sample.txt
python hybrid_retrieval_weights_budgeted_eval.py --input sample.txt --json
```

输入文件按行解析。协议「预算内评测」使用分隔符 `,` 区分标签与载荷。

### 用法

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--input` | 输入文件路径 | 无（必填） |
| `--limit` | 只处理前 N 行 | 0 表示不限 |
| `--json` | 以 JSON 输出结果 | 关闭 |
| `--threshold` | 判定阈值 | 0 |
| `--budget` | 预算条数 | 50 |
| `--bins` | 分桶数量 | 10 |
| `--components` | 组件列表（逗号分隔） | 无 |

### 输出

```text
读取 1 个文件，共 3 条记录
处理完成，耗时 0.002s
```

### 判定规则

加入第 k 条结果后的增量收益低于阈值即为无效。

报告每个 k 的累计收益曲线。

### 复现步骤

1. 按上面的分隔符准备输入文件，每行一条样本；
2. 运行 `python hybrid_retrieval_weights_budgeted_eval.py --input sample.txt --json`；
3. 记录运行环境、输入文件与完整输出；
4. **未运行的指标不要引用**：本仓库只提供测量方法与判定规则，
   不预填任何实测数字。填入实测值前请确认对应命令与输入一致。

### 适用与不适用

- 适用：需要可脚本化、可离线复核的「混合检索的权重调节」测量。
- 不适用：需要真实线上流量回放或分布式压测的场景。

### 与同类方案的区别

同类脚本通常只输出一个总数，无法回答「哪一段出的问题」。
这个实现把 marginal_gain 拆成可核对的分量，并明确给出判定规则与反例，
让人能追问结论是怎么来的，而不是接受一个无法追问来源的数字。

### 来源与参考

- Python 官方文档 argparse：<https://docs.python.org/3/library/argparse.html>
- Python 官方文档 statistics：<https://docs.python.org/3/library/statistics.html>
