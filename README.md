# pinyin_hem_demo（纯命令行 Demo）

当前仓库包含一个**纯命令行**的 Python Demo，用来验证“前缀生长 + 投票分歧收集”的最小闭环：

- 从 seed 前缀池开始（内置默认 seeds，也可通过 `--seed-file` 传入）
- 运行多轮**前缀生长**（新前缀会加入池子；旧前缀保留；整体做去重）
- 用一个 toy expander 生成候选字符串
- 用 **≥2 个拼音“模型”**投票，将**不一致**样本追加写入 JSONL

> 说明：当前版本的 expander 与拼音模型都是 **mock / 规则映射**，目的是离线可跑并稳定触发分歧；后续再替换为 Ollama top-k 与真实模型调用。

## 运行

```bash
python3 prefix_grow_cli.py --iters 5
```

默认会把分歧结果追加写到 `data/disagreements.jsonl`。

## 常用参数

```bash
python3 prefix_grow_cli.py \
  --iters 10 \
  --batch-size 64 \
  --candidates-per-prefix 16 \
  --max-prefix-chars 6 \
  --random-seed 0
```
