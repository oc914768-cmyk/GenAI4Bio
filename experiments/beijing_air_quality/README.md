# 北京空气质量补全实验

这份存档记录 2026 年 12 月 28 日至 30 日的两组实验。两组都用北京多站点逐小时观测，对比 Flow 和 stDiff 在共享平移校准前后的补全误差。

| 实验 | 数据划分 | 要回答的问题 |
|---|---|---|
| [Experiment B](reported/experiment_b.csv) | 8 个源站训练，另 4 个目标站评估 | 在真实跨站差异下，校准能否降低补全误差？ |
| [Condition & Label Domain Shift](reported/condition_label_domain_shift.csv) | 只把 8 个源站的数据随机分为 127,865 和 127,864 行，再人为加入偏移 | 观测列和待补全列的偏移方向、幅度如何影响校准？ |

## 结果与证据范围

**以下数字来自当次运行的汇报记录，保留当时显示的精度。** 结果表中的百分比按五折等权汇总，负数表示误差下降。MSE 使用模型评分尺度。四舍五入后的 MSE 不能精确反推百分比。

| 场景（校准强度 α = 1） | 观测列偏移 | 待补全列偏移 | Flow 的 MSE 变化 | stDiff 的 MSE 变化 |
|---|---:|---:|---:|---:|
| 真实跨站 | 实测 | 实测 | +0.22% | +0.46% |
| A 无偏移 | 0 | 0 | 约 0 | 约 0 |
| B 同向等幅 | +0.2 | +0.2 | −73.73% | −70.21% |
| C 同向不同幅 | +0.2 | +0.1 | −58.92% | −55.03% |
| D 仅观测列 | +0.2 | 0 | −29.65% | −27.72% |
| E 反向 | +0.2 | −0.2 | +17.95% | +11.32% |
| F 仅待补全列 | 0 | +0.2 | 约 0 | 约 0 |

真实跨站实验中，Flow 的 MSE 从 0.008779 变为 0.008799，stDiff 从 0.008564 变为 0.008603。只有第 2 折选到了非零平移。受控实验中，B 到 E 的观测分布差异 MMD² 均从 0.148856 降到 0.004895，但 E 组补全误差上升。仅靠观测列分布更接近，无法保证隐藏列补得更准。A、F 组只保留了“约 0”的描述，CSV 用 near_zero 标出，精确值留空。

### 两次运行的存档范围

| 运行日期（北京时间） | 设备 | 现有证据 |
|---|---|---|
| 12 月 29 日 | CPU | 备份最后更新于 12:26，核验了 8 个训练折的权重。 |
| 12 月 30 日 | Tesla T4 | 独立从头训练，未复用 CPU 权重。运行记录显示 60 个训练折均通过验证，产生 370 条逐折配对记录。六张原始 CSV 和这次运行的权重均未找回。 |

本页的 MSE 变化及观测分布差异来自 12 月 30 日的 T4 运行。该次运行未挂载 Drive，Colab 笔记本启用了不保存输出的设置，结果归档下载超时。reported/ 下两张表由当时的汇报记录整理，无法据此重算全部统计量。

- [可核验的中间结果](archive/checkpoint_validation.csv)来自 CPU 备份，包括 Experiment B 的 Flow 源模型 5 折和目标种子 1212 的前 3 折。它们是训练验证指标，不能用来代替校准前后的配对评估。备份含训练历史、权重、验证文件和受控实验的划分。
- 归档时只做文件完整性与准备流程检查。再次训练产生的结果应与上述历史摘要分开保存。

## 数据与配置

数据为 Chen, S. (2017), [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G)，UCI Machine Learning Repository，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。原始数据见 [uci501.zip](inputs/uci501.zip)。保留 420,768 条记录中的 382,168 条完整记录，按站点拆分，风向转换为正弦和余弦，其他指标使用固定平移和缩放。详见[站点统计](protocol/site_counts.csv)和[预处理](code/preprocessing.py)。

- [原始运行包](inputs/AQ_9ece6d2.zip)含 aq/source.h5ad（255,729 行）、aq/target.h5ad（126,439 行）、当时的脚本和 [9ece6d2](https://github.com/leafheavy/GenAI4Bio/commit/9ece6d2aee367a32a4763605ee999fc83a54bee6) 代码快照。仓库主项目已同步到 [23edb45](https://github.com/leafheavy/GenAI4Bio/commit/23edb458c8163ef6d09df0ecdc20d82c2ac04d7d)，该提交修复了最佳检查点判断。历史运行通过 code/patch.py 在进程内处理这个问题。复现时使用原始运行包，避免重复修复。
- [CPU 备份配置](protocol/config.json)中的 device 只描述 12 月 29 日的运行。两次运行均采用五个特征折，依次遮蔽 PM2.5/PM10、CO/SO₂、NO₂/O₃、TEMP/DEWP/RAIN、PRES/wd_sin/wd_cos/WSPM。源模型种子 1202，目标参考模型按 60/20/20 划分。真实跨站用目标种子 1212、1213、1214，受控实验用 1212。每折共享平移，受控实验扫描 α ∈ {0, 0.25, 0.5, 0.75, 1, 1.25}。
- 每个模型训练 10 轮。每折抽 32 个测试样本，每个样本用 16 条拟合路径和 16 条评价路径，8 个时点或区间，DDPM 600 步或 RK4 150 步。不能将结果解释为目标域全量测试。flow_protocol.json 和 flow_evaluation.json 来自早期数据准备，仅复用数据哈希、列名、分折与训练批量。实际参数见 run_aq.py 和 config.json。
- [受控划分](protocol/split.json)使用种子 0。协议文件中的 sc 和 spatial 分别对应本任务的源域与目标域。

## 复现

在本目录执行。前两步只需要 Python 3 标准库。prepare 会合并三段 CPU 存档并校验 SHA-256，在 work/ 生成 CPU_partial_8_of_60.zip，同时解压历史输入。默认从头训练，避免把不完整的 CPU 权重混入新运行。

```bash
python reproduce.py verify
python reproduce.py prepare
# 在已安装 PyTorch、torchvision 和项目依赖的环境中运行
python reproduce.py run
```

也可在 Colab 打开[实验笔记本](AQ_ExperimentB_ConditionLabel.ipynb)，上传原始运行包。公开版移除了个人网盘路径，将可选挂载单元移至训练之前。code/ 下保留了可单独阅读的运行、批量采样、汇总和验证脚本。

复跑成功后，work/sampled/ 应包含 five_fold.csv（74 行）、paired.csv（370 行）、features.csv（26 行）、seeds.csv（30 行）、gates.csv（60 行）和 samples.csv（64 行）。[汇总脚本](code/aggregate.py)检查行数、重复记录、误差差值和零强度对照。passed_folds 少于 5 的结果仅供诊断。请在关闭运行环境前另存结果。所有归档文件的校验值见 [SHA256SUMS](SHA256SUMS)。
