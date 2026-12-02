# Backchannel 文本分类器

本地训练的字符 1–4 gram TF-IDF + 逻辑回归。无需大模型、API 或 GPU。
输入仅为 STT 当前已到达的文本，1 表示允许 bot 继续，0 表示打断。仅用于 bot 播放期间。

## 小模型的优势

- **亚毫秒级推理，流式文本随到随判**：预热后单条推理耗时在 1 ms 以内（含文本规范化与特征提取；v1 中位 ~0.43 ms / P95 ~0.54 ms，v2 中位 ~0.66 ms / P95 ~0.77 ms，不含 STT、网络、冷启动与并发开销）。流式 STT 每吐出一个新前缀即可实时重判，几乎无感知延迟。
- **轻量、零外部依赖**：序列化后的模型仅约 20–35 KB（v1 ~19 KB，v2 ~34 KB），纯本地 CPU 运行，不依赖大模型、GPU 或外部推理 API，易嵌入现有语音/对话服务。
- **badcase 秒级迭代**：当前数据规模下单次训练仅需毫秒至亚秒级（v1 拟合 ~0.01 s，v2 16 候选验证集搜索 ~0.29 s）。线上发现新 badcase 后，补充样本并重跑脚本即可快速产出新版本模型。
- **大幅减少附和类误打断（false interruption）**：能拦截 bot 播放期间“嗯”“啊”“对”“好的”等常见短附和（若 STT 会将咳嗽等声音转写成特定文本，也可通过补充对应样本覆盖）。在当前合成测试集上，v2 召回约 81.4%（35/43）的 backchannel 样本（误放行率 5.5%，3/55）；若后续在真实线上流量中同样验证误放行可控，有望过滤掉接近 80% 的文本附和类误打断（注：该数字来自当前合成测试集迭代对比，不代表已验证的线上效果，也不等同于所有类型误打断整体下降 80%）。

## 已完成的训练

结果在 `runs/baseline_v1/`，先看 `metrics.md`；完整机器可读指标在 `metrics.json`。
模型在 `model.joblib`，逐条预测在 `predictions.csv`，测试错例在 `test_errors.csv`。

本次训练使用 data.xlsx 中的建议标签。没有填写 human_label 的条目不会被假装为人工审核数据。
这是合成数据冷启动实验，不能作为线上真实 STT 效果证明。

## 运行

### v2 优化版本

已生成 `runs/optimized_v2/`，先看其中的 `metrics.md`。新增长度、首尾字符片段特征，比较二值词频/TF-IDF 和正则强度，共 16 个候选，只按验证集选优。原始 Excel 与 v1 输出保留。

```bash
python train_v2.py
python predict.py --model runs/optimized_v2/model.joblib '对对' '对对但是先停一下'
```

默认 v2 目录已经存在，重新试验需 `python train_v2.py --output runs/experiment_v2_new`。
v1 测试错例已看过，v2 同一测试集仅作迭代比较。v2 提高召回但误放行增加，不是所有指标都优于 v1；不能直接认为适合线上替换。

当前文件夹已有 `.venv`：

```bash
cd ~/Desktop/back-channel
source .venv/bin/activate
python predict.py --model runs/baseline_v1/model.joblib '嗯对对' '对但是先停一下'

# 修改 Excel 后重新训练，会自动创建新的 runs/时间戳 目录
python train.py

# 自定义路径、误放行约束
python train.py --data data.xlsx --output runs/experiment_2 --max-false-pass-rate 0.05
```

新机器安装：Python 3.10+，`python -m venv .venv`，激活后 `pip install -r requirements.txt`。
`runs/baseline_v1/environment.txt` 保存本次确切依赖版本。

## 调整与评估

- 编辑 human_label 为 0/1 优先于原 label；review_status=排除 的条目不训练。
- 保留 id/group_id/utterance_id。所有相关改写、同次流式前缀及规范化重复文本按连通组隔离。
- 固定 seed 做约 60/20/20 的分组划分，比例不是严格的样本数比例。不按测试成绩挑 seed。
- TF-IDF 词表只在训练集拟合。验证集选择阈值，测试集独立报告，不做最终全量重训。
- 误放行：应打断却被放行，分母是所有应打断样本。优先减少此类错误，但过于保守会漏掉附和。
- 若验证集约束下只剩全部打断，报告会明确指出，不把零误放行当作成功。
- score 是未独立校准的模型分数。`feature_weights.csv` 可解释特征倾向，不能保证符合完整语义。
- 模型保持加载，后续 STT 更新时重新调用 predict；不要把最早的附和判定锁定整个用户发言。
- 改变 Excel 后，原指标仍属于旧快照；metrics.json 的 data_sha256 可用于核对输入。
- 仅加载可信来源的 joblib 文件。

## 代码结构

```text
bcmodel/data.py      Excel 读取、标签选择、规范化和分组
bcmodel/model.py     fit / scores / predict / save / load
bcmodel/trainer.py   划分、训练、验证阈值、指标、错例和报告
train.py            训练入口
predict.py          本地预测入口
tests/              关键行为检查
```

测试：`python -m unittest discover -s tests -v`。
