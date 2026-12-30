# quant_ml

[课程目录](docs/README.md)收录了学习路线和第 1 至 45 天的教程，每篇均提供 Markdown 和 PDF。跟随本项目实践，可从第 21 天的 A 股数据集构建开始。

使用项目虚拟环境：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 数据构建与训练

`python main.py` 下载行情、构建量价特征，再补充基本面。
如果已有 `data/processed/features.parquet`，可直接从补充步骤开始：

```bash
python -m scripts.supplement_fundamentals
python -m scripts.build_ml_features
python -m scripts.build_ml_dataset
python -m scripts.clean_ml_dataset
python -m scripts.scale_ml_dataset
python -m scripts.split_ml_dataset
python -m scripts.train_linear_model
```

基本面股票池取自特征表。原始下载表保存在 `data/raw/fundamentals/`；
补充脚本默认复用缓存，加 `--refresh` 可重新下载。
首次补充前的特征表备份为 `features_before_fundamentals.parquet`。
下载或覆盖检查失败时不写入特征表；不补零、不向历史回填未来值。

- PE：AkShare `stock_value_em` 的 `PE(TTM)`。
- PB：同一接口的 `市净率`（MRQ）。估值按交易日精确匹配，不使用复权价格重算。
- ROE：`stock_financial_analysis_indicator_em` 的 `ROEJQ`，报告期累计加权净资产收益率，单位为百分数，非年化或 TTM。
- 财务接口返回的历史值可能经过修订。可用日期取 `NOTICE_DATE` 与 `UPDATE_DATE` 较晚者，仅用于严格晚于该日期的交易日。
  每日选择已经可用的最新报告期，旧报告修订不覆盖新报告。
  `roe_report_date`、`roe_notice_date`、`roe_update_date`、`roe_available_date` 保留用于追溯。
- 该处理保守延迟了部分财务信息，可能使用较旧报告；接口不是完整的历史版本库，不能据此宣称已完成严格 PIT 审计。
  每日估值的历史修订以及原行情后复权口径仍需要独立审计。

测试：`python -m pytest -q`。

默认股票池在 `main.py` 中配置，包含 20 只股票，历史区间为 2024–2025 年。
这是固定的教学研究样本池，不是历史指数成分股池。
修改股票池后须从 `python main.py` 开始重建全部数据，并重新训练模型。
上述线性模型训练命令可使用 `python -m scripts.train_linear_model --min-ic-stocks 5`。
LightGBM 训练和特征重要性分析命令：

```bash
python -m scripts.train_lightgbm
python -m scripts.analyze_feature_importance
```

特征重要性分析要求每天至少 5 条完整有效样本；扩大股票池后仍需检查清洗后的每日覆盖。
旧模型及比较报告不会因重建数据自动更新，需要重新运行对应训练和比较脚本。
