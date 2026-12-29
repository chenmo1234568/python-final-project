# 基于Python的大学生自杀风险筛查数据解析与预测

2026 秋《基于Python的问题解析》期末大作业  
作者：费戈（学号：2026104375）

本项目使用公开的英国大学生心理健康调查数据，完成数据质量审计、探索性数据分析、三种机器学习模型的调参与比较，并以可复现的 Python 工程组织全部分析。报告文件为 `费戈+2026104375+期末大作业.pdf`，LaTeX 源文件位于 `report/`，代码、处理后的数据与输出均在本仓库中。

## 一、数据来源与使用边界

- 数据文章：Akram et al. (2023), *Scientific Data* 10:621，DOI: [10.1038/s41597-023-02520-5](https://doi.org/10.1038/s41597-023-02520-5)。
- 数据版本：figshare 记录 v2，DOI: [10.6084/m9.figshare.24052236.v2](https://doi.org/10.6084/m9.figshare.24052236.v2)，许可协议为 CC BY 4.0。
- 原始数据包含 1,408 份英国大学生在线问卷，覆盖五所大学及其他院校；本项目使用去标识的派生分析数据 `data/analysis_data.csv`。
- 原始发布包中的 `Instatution_Other` 自由文本字段含少量校名、邮箱与备注，存在再识别风险，因此本仓库**不分发原始文件与自由文本字段**；完整原始数据可通过上述 DOI 获取。派生数据仅保留匿名化的院校分组、量表总分与建模所需变量。
- 本项目为横断面观察性分析，结论仅用于说明当前样本中的关联与筛查分层，不构成因果推断、临床诊断或个体自杀预测。

## 二、环境与依赖

项目在 Windows 11、Python 3.14.3 下开发和运行，使用的主要包版本如下（见 `requirements.txt`）：

| 包 | 版本 |
|---|---|
| numpy | 2.4.2 |
| pandas | 3.0.1 |
| scikit-learn | 1.8.0 |
| scipy | 1.17.1 |
| matplotlib | 3.10.8 |

安装依赖：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 三、复现步骤

在项目根目录执行：

```bash
# 1. 运行完整分析：清洗、划分、调参、评估、绘图、写出表格
python run_analysis.py

# 2. 运行单元测试（8 项）
python -m unittest discover -s tests -v

# 3. 重新编译报告（可选，需要 XeLaTeX 与 ctex 宏包）
cd report
xelatex main.tex
xelatex main.tex
```

主要输出：

- `outputs/figures/`：四张报告图（PDF 与 PNG）。
- `outputs/tables/`：样本特征表、调参表、模型性能表及辅助 CSV。
- `outputs/metrics/`：指标 JSON、模型比较、测试集预测与运行日志。
- `费戈+2026104375+期末大作业.pdf`：最终报告（正文 11 页，符合不超过 15 页的要求）。

随机种子固定为 `20261215`。数据按 `institution_group × sbq_pos` 分层，以 70/30 划分；训练集 980 人（事件 365），测试集 421 人（事件 157）。测试集只在最终评估中使用一次。

## 四、项目结构

```text
python_final_project/
├── data/
│   └── analysis_data.csv          # 去标识的派生分析数据（1,408 行）
├── src/
│   ├── config.py                  # 路径、变量、随机种子、模型名称
│   ├── exceptions.py              # 自定义异常层级
│   ├── dataset.py                 # StudentMentalHealthDataset：加载、校验、清洗、描述
│   ├── modeling.py                # RiskModelBenchmark：调参、评估、比较
│   ├── metrics.py                 # DeLong AUC、Brier、校准、阈值操作特征
│   └── plotting.py                # 四张图的绘制
├── run_analysis.py                # 端到端入口
├── tests/
│   └── test_pipeline.py           # 8 项 unittest 测试
├── report/
│   ├── main.tex                   # 报告源文件（无参考文献）
│   ├── main.pdf                   # 编译结果
│   └── tables/                    # 报告表格
├── outputs/                       # 图、表、指标、日志
├── requirements.txt
└── README.md
```

## 五、变量说明

| 变量 | 含义 |
|---|---|
| `sbq` / `sbq_pos` | SBQ-R 总分；`sbq_pos=1` 表示 SBQ-R ≥ 7（筛查阳性） |
| `age` / `age5` | 年龄；年龄（每 5 岁） |
| `female` | 女性（1=是，0=否） |
| `undergrad` | 本科在读（1=是，0=否） |
| `white` | White 族裔（含全部 White 类别；1=是，0=否） |
| `institution_group` | 匿名院校分组：A–E、Other、Missing |
| `loneliness` | UCLA-3 孤独总分（20–80） |
| `insomnia` | 失眠严重度 = 32 − SCI（0–32，越高越重） |
| `stress` | PSS-10 感知压力总分（0–40） |
| `phq8` | PHQ-8 抑郁总分（0–24，已去掉条目 9） |
| `gad7` | GAD-7 焦虑总分（0–21） |
| `pq16` | PQ-16 精神病样体验总分（0–16） |
| `phq_item9` | PHQ-9 条目 9（自杀/自伤意念），仅用于泄漏审计 |
| `included_primary` | 是否进入主分析（1=是，0=否） |

## 六、代码要点

- **类的定义**：`StudentMentalHealthDataset` 封装数据加载、校验、清洗与描述性表；`RiskModelBenchmark` 管理训练—测试划分上的调参、OOF 预测、阈值选择与测试评估。
- **异常处理**：`ProjectError` 及其子类区分 `DataLoadError`、`SchemaError`、`DataQualityError`、`ModelConfigurationError`、`ModelingError`；加载、校验、调参和预测环节均使用 `try/except` 转换和抛出明确异常。
- **函数调用**：`run_analysis.py` 的 `main()` 调用 `StudentMentalHealthDataset().load().clean()`、`split_dataset()`、`RiskModelBenchmark.run()`、绘图函数与输出函数；`tests/` 验证错误输入会被明确拒绝。
- **调参**：Logistic 回归（L2 正则，C 网格）、随机森林（深度/叶节点）、梯度提升树（学习率/深度），均使用训练集 5 折分层交叉验证的 ROC AUC；测试集不参与调参。
- **测试**：`python -m unittest discover -s tests -v`，8 项测试全部通过。

## 七、主要结果

- 原始 1,408 条，排除 7 条，主分析 1,401 条；筛查阳性 522 条（37.3%）。
- 测试集 AUC：Logistic 回归 0.819（95% CI 0.778–0.860）、随机森林 0.823（0.783–0.864）、梯度提升树 0.817（0.776–0.857）；相对 Logistic 的 ΔAUC 分别为 +0.005（p=0.462）与 −0.002（p=0.781）。
- Logistic 回归的交叉验证 AUC 最高（0.818），校准斜率 1.11；随机森林校准斜率 1.35，提示需要重新校准；梯度提升树特异度较高但灵敏度较低。
- 结论：在本数据与当前特征集下，复杂模型没有带来稳定、显著的增量；Logistic 回归在判别力、校准与可解释性之间更均衡；结果仅适用于筛查分层与需求评估，不能用于个体自杀预测或因果解释。

## 八、报告与 GitHub

- 最终报告：`费戈+2026104375+期末大作业.pdf`（正文 12 页；无参考文献；含数据来源、EDA、类/异常/函数、调参、三模型比较与结论）。
- GitHub 仓库：<https://github.com/chenmo1234568/python-final-project>
- 若在本机推送，可使用：

```bash
git remote add origin https://github.com/chenmo1234568/python-final-project.git
git branch -M main
git push -u origin main
```

## 九、许可与致谢

数据由 Akram 等（2023）发布，遵循 CC BY 4.0 许可；使用时应引用原文与 figshare 记录。本仓库代码与报告为课程作业成果，仅用于教学与研究复现；报告中的结论受横断面设计、自报测量与样本构成限制。
