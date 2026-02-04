# pinyin_hem_demo（纯命令行 Demo）

当前仓库包含一个**纯命令行**的 Python Demo，用来验证“前缀生长 + 投票分歧收集”的最小闭环：

- 从 seed 前缀池开始（内置默认 seeds，也可通过 `--seed-file` 传入）
- 运行多轮**前缀生长**（新前缀会加入池子；旧前缀保留；整体做去重）
- 用一个 toy expander 生成候选字符串
- 用 **≥2 个拼音“模型”**投票，将**不一致**样本追加写入 JSONL

支持两种模式：

- `--expander-mode toy` / `--pinyin-mode mock`：离线可跑（toy + 规则映射），用于快速验证流程
- `--expander-mode ollama` / `--pinyin-mode ollama`：通过本地 Ollama 真跑（例如 `gemma3:1b` vs `gemma3:4b`）

## 运行

```bash
python3 prefix_grow_cli.py --iters 5
```

默认会把分歧结果追加写到 `data/disagreements.jsonl`。

## 用 Ollama 真跑（gemma3:1b vs gemma3:4b）

前提：本机已启动 Ollama，并且本地已有模型（可用 `ollama list` 查看）。

```bash
python3 prefix_grow_cli.py \
  --expander-mode ollama \
  --pinyin-mode ollama \
  --ollama-expand-model gemma3:1b \
  --ollama-pinyin-models gemma3:1b,gemma3:4b \
  --iters 3 \
  --batch-size 8 \
  --candidates-per-prefix 4 \
  --expand-max-steps 2 \
  --expand-beam-width 4 \
  --expand-topk 5
```

## 常用参数

```bash
python3 prefix_grow_cli.py \
  --iters 10 \
  --batch-size 64 \
  --candidates-per-prefix 16 \
  --max-prefix-chars 6 \
  --random-seed 0
```
