下面是把你描述的系统整理成 **gemini-cli / codex 可直接照着实现的 Python + HTML SPEC（Markdown）**，并附上一个 **通过 Ollama 调用 Gemma（含 top-k logprobs）的最小 demo**。

> 同时，Ollama 的 `/api/generate` 与 `/api/chat` 已支持 `logprobs` 与 `top_logprobs`，可用来拿每步的 top-k 候选 token。([Ollama 文档][2])

---

# SPEC: 前缀生长 + top-k 补全 + 拼音多模型投票分歧收集器（Python + HTML）

## 1. 目标与核心行为

### 1.1 目标

* 从**6000+ 常用中文单字**作为起始种子（prefix pool 的初始状态）。
* prefix 会随着运行**逐渐“长大”**（从单字扩展为多字前缀）。
* 每轮从 prefix pool 里按权重抽取一个子集，对每个 prefix：

  1. 用本地 Gemma（通过 Ollama）获取 **top-k（k=1 或 k=2）** 的下一步候选 token，并用这些候选进行多步扩展，生成“一大堆补全”（不要求是完整词组）。
  2. 将每条补全文本送给：

     * 本地 Gemma（同一个 gemma:1b/gemma3:1b 也可承担“拼音标注模型”角色）
     * 若干 cloud 模型（可配置多个 provider）
       让它们输出**汉语拼音**。
  3. 进行投票：只收集**vote 不一致**的样本。
* UI：只在一个独立文本区展示“分歧样本流”（disagreements stream）。
* 落盘：分歧样本定期写入磁盘（JSONL），并保存 prefix 权重/统计以支持断点续跑。
* 反馈采样：如果某个 prefix **刚产出分歧**，下一轮它被选中的概率应更高（短期 boost，随时间衰减）。

### 1.2 非目标（避免 scope creep）

* 不做中文分词/词典校验（补全可以是半截短语）。
* 不追求最高吞吐；先以可运行 demo 为主。
* 不做复杂用户权限系统；本地跑即可。

---

## 2. 架构概览

### 2.1 组件

* **Python 后端（FastAPI）**

  * PrefixPool：管理 prefix 集合、权重、统计、增量生长。
  * Expander：用 Ollama + logprobs/top_logprobs 做 top-k 扩展生成补全。
  * PinyinVoter：调用多个模型输出拼音并做归一化与投票判定。
  * Storage：分歧样本 JSONL + prefix 状态 JSON（或 SQLite 可选）。
  * StreamHub：把分歧事件实时推送给前端（SSE）。
* **HTML 前端（单页）**

  * 一个只追加输出的 `<textarea>`/`<pre>`：只显示分歧事件。
  * 一个状态区：吞吐、计数、最后落盘时间、当前参数。
  * 控制按钮：Start/Stop、手动 Flush、下载最近 JSONL（可选）。

### 2.2 数据流

1. Load seeds（6000+ 汉字）→ 初始化 prefix pool
2. Main loop（每轮）：

   * weighted sample 抽取 prefix 子集
   * 对每 prefix：expand → candidates（多条补全）
   * 对每 candidate：multi-model pinyin → normalize → vote
   * 若 disagreement：emit SSE → append UI → write JSONL（批量/定时）
   * 更新 prefix 权重（分歧触发 boost）+ prefix “生长”

---

## 3. 关键数据结构

### 3.1 Prefix 状态（内存 + 可落盘）

```python
PrefixState = {
  "text": str,                # prefix 文本
  "base_w": float,            # 基础权重
  "boost": float,             # 近期分歧加成（会衰减）
  "last_boost_ts": float,     # 最近一次 boost 的时间戳
  "seen": int,                # 被抽到的次数
  "expanded": int,            # 生成过补全的次数
  "disagreements": int,       # 触发分歧的次数
}
```

### 3.2 分歧样本记录（JSONL 每行一条）

```json
{
  "ts": "2026-02-04T12:34:56.789Z",
  "prefix": "中",
  "candidate": "中国人",
  "expand": {
    "k": 2,
    "max_steps": 6,
    "beam_width": 16,
    "score": -3.21
  },
  "votes": [
    {"model": "local_gemma", "raw": "zhong1 guo2 ren2", "norm": "zhong1 guo2 ren2"},
    {"model": "cloud_x",     "raw": "zhong1 guo2 ren2", "norm": "zhong1 guo2 ren2"},
    {"model": "cloud_y",     "raw": "zhong1 guo2 ren2 / zhong4 ...", "norm": "zhong1 guo2 ren2/z..."}
  ],
  "decision": {
    "consensus": false,
    "clusters": {
      "zhong1 guo2 ren2": ["local_gemma", "cloud_x"],
      "zhong1 guo2 ren2/z...": ["cloud_y"]
    }
  }
}
```

---

## 4. Ollama top-k 获取方式（logprobs / top_logprobs）

### 4.1 关键点

* 用 `/api/generate`（或 `/api/chat`）请求中开启：

  * `logprobs: true`
  * `top_logprobs: k`
* 且将 `options.num_predict = 1`（只生成 1 个 token），就可以把“下一步 top-k 候选”读出来。
  Ollama API 文档明确了 `logprobs` 返回结构包含 `top_logprobs` 列表。([Ollama 文档][2])

### 4.2 最小 demo：Python 调用 Ollama + 读取 top-2

> 你可以把 `MODEL` 改成 `gemma:1b`（如果你本地有该 tag）。默认用 `gemma3:1b`。([Ollama][3])

```python
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "gemma3:1b"   # 或者你本地的 "gemma:1b"

def next_token_topk(prefix: str, k: int = 2):
    payload = {
        "model": MODEL,
        "prompt": prefix,
        "stream": False,
        "raw": True,
        "logprobs": True,
        "top_logprobs": k,
        "options": {
            "num_predict": 1,
            "temperature": 0.0
        }
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()

    # data["logprobs"] 是一个 list，每个元素对应一个生成 token 的概率信息
    lp0 = data["logprobs"][0]
    # lp0["top_logprobs"] 是候选 token 列表
    return {
        "generated": data.get("response", ""),
        "token": lp0.get("token"),
        "top": lp0.get("top_logprobs", [])
    }

if __name__ == "__main__":
    out = next_token_topk("中国", k=2)
    print("generated:", repr(out["generated"]))
    print("token:", repr(out["token"]))
    for i, t in enumerate(out["top"], 1):
        print(i, repr(t["token"]), t["logprob"])
```

---

## 5. 补全生成（Expander）设计

### 5.1 输入输出

* 输入：prefix（字符串）、k∈{1,2}、max_steps、beam_width、stop_rules
* 输出：若干 candidates（字符串），每条附带累计 logprob 分数（可选）

### 5.2 推荐算法：Beam Search（用 top-k 扩展）

为避免 `k=2` 指数爆炸，使用 beam：

* 初始 beam = [(prefix, score=0)]
* 重复 step=1..max_steps：

  * 对 beam 里的每个 item 调用 `next_token_topk(text, k)`
  * 用返回的 `top_logprobs` 扩展出最多 k 个新 beam
  * 累加分数：score += logprob
  * 合并所有扩展后，保留 score 最好的 beam_width 条
  * stop：如果新 token 命中 stop（换行、句号、空输出、长度等）可提前终止该 beam
* candidates：取最终 beam 的 text（或每步都可产出中间候选）

### 5.3 token 文本清洗

Gemma 系列常见 SentencePiece 形式 token，可能含 `▁` 表示空格。建议：

* token_text = token.replace("▁", " ")
* 若 token_text 是纯空白或换行，视为 stop 或降权
* 可选：过滤掉包含控制字符的 token

---

## 6. prefix 生长（PrefixPool）策略

### 6.1 初始化

* `seed_chars.txt`：每行一个常用汉字（6000+），启动时读入。
* 初始 prefix pool：每个字符作为 prefix，base_w=1。

### 6.2 生长规则（把补全“喂回”前缀池）

当对 prefix 生成了 candidate = prefix + suffix：

* 取 candidate 的前若干个长度，加入 pool（如果不存在）：

  * 例如新增：candidate[:2], candidate[:3] ... 直到 `MAX_PREFIX_CHARS`
* 新增 prefix 初始 base_w 可设小一些（例如 0.2），避免立刻淹没原始单字池。

---

## 7. “分歧更易再被抽中”的采样权重

### 7.1 权重公式（短期 boost + 指数衰减）

对每个 prefix：

* `w = base_w + boost * exp(-(now - last_boost_ts)/half_life_sec)`

当某 prefix 产出一次 disagreement：

* `boost += DISAGREE_BOOST`（例如 +5）
* `last_boost_ts = now`
* `disagreements += 1`

### 7.2 抽样

* 每轮抽 `PREFIX_BATCH_SIZE` 个 prefix（不放回或近似不放回）
* 使用 `random.choices(population, weights=...)`（放回）+ 去重，或实现加权不放回抽样。

---

## 8. 拼音标注与投票（PinyinVoter）

### 8.1 统一输出格式（强烈建议）

为了最大化“可比性”，对所有模型都要求输出：

* **小写**
* **拼音用空格分隔**
* **声调用数字 1-5（轻声=5）**
* **只输出拼音，不要解释，不要额外字符**

### 8.2 提示词模板（所有模型共用）

```
你是一个汉语拼音标注器。
请为下面的中文字符串标注标准汉语拼音（普通话），输出规则：
1) 只输出拼音，不要解释
2) 拼音小写
3) 每个汉字一个拼音音节，用空格分隔
4) 声调用数字1-5表示（轻声用5）
输入：{TEXT}
输出：
```

### 8.3 归一化（normalize）规则

对模型 raw 输出做 norm：

* strip
* 全部小写
* 将多个空白归一为单空格
* 将 `ü`/`u:` 统一成 `v`（或统一成 `ü`，但要一致）
* 移除非 `[a-z0-9 vü:/ ]` 的字符（谨慎：别误删合法分隔符）
* 可选：如果模型输出行数>1，只取第一行

### 8.4 投票与分歧判定

* votes = {model_name: norm}
* 如果所有 norm 完全相同 → consensus
* 否则 → disagreement

  * clusters：按 norm 分组，记录每组有哪些模型

只把 disagreement 事件：

* 推送到前端文本区
* 写入 JSONL

---

## 9. 存储（Storage）

### 9.1 文件

* `data/disagreements.jsonl`：分歧样本追加写
* `data/prefix_state.json`：prefix pool 的状态（定时覆盖写）
* `data/cache.json`（可选）：拼音标注缓存（text→votes），减少 cloud 花费

### 9.2 定时落盘策略

* `DISK_FLUSH_INTERVAL_SEC`（例如 10s）
* 或累计 `DISK_FLUSH_EVERY_N`（例如 50 条 disagreement）
* 落盘时机：

  * 写 JSONL（append）
  * 保存 prefix_state（atomic write：写临时文件再 rename）

---

## 10. 后端 API（FastAPI）

### 10.1 路由

* `GET /`：返回 `index.html`
* `POST /api/start`：启动主循环任务
* `POST /api/stop`：停止主循环任务
* `GET /api/status`：返回 counters + config + last_flush_ts
* `GET /api/events`：SSE，持续推送分歧事件（每条是 JSON 字符串）
* `POST /api/flush`：立即落盘（可选）
* `GET /api/download/disagreements`：下载 JSONL（可选）

### 10.2 并发与限速

* 本地 Ollama：可并发但建议限制（例如 2~4 workers）
* cloud 模型：每个 provider 做 rate limit（token bucket 或 asyncio semaphore）
* 对同一 candidate 的 pinyin 请求可并发发送，但要设超时与重试。

---

## 11. 前端（HTML 单页）SPEC

### 11.1 布局

* 顶部状态栏：

  * 运行状态 running/stopped
  * prefix 总数、已处理 prefix 数
  * 已生成 candidate 数
  * disagreement 数
  * 最后落盘时间
* 主体：

  * 左：按钮（Start/Stop/Flush）+ 参数（k, max_steps, beam_width, batch_size）
  * 右：**一个独立文本区**（只显示 disagreement）

### 11.2 SSE 渲染规则

* 前端使用 `new EventSource("/api/events")`
* 收到 event data（JSON 字符串）后：

  * 将其格式化为单行或多行文本（推荐单行，便于 grep）
  * append 到 textarea/pre
  * 自动滚动到底部

### 11.3 最小 HTML 草案

```html
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Pinyin Vote Disagreements</title>
  <style>
    body { font-family: sans-serif; margin: 12px; }
    #log { width: 100%; height: 70vh; white-space: pre; }
    .row { display: flex; gap: 12px; }
    .col { flex: 1; }
  </style>
</head>
<body>
  <h2>Pinyin Vote Disagreements</h2>

  <div class="row">
    <div class="col">
      <button id="startBtn">Start</button>
      <button id="stopBtn">Stop</button>
      <button id="flushBtn">Flush</button>
      <pre id="status">loading...</pre>
    </div>
    <div class="col">
      <textarea id="log" readonly></textarea>
    </div>
  </div>

<script>
async function post(url) { await fetch(url, {method: "POST"}); }

document.getElementById("startBtn").onclick = () => post("/api/start");
document.getElementById("stopBtn").onclick  = () => post("/api/stop");
document.getElementById("flushBtn").onclick = () => post("/api/flush");

async function refreshStatus(){
  const r = await fetch("/api/status");
  const j = await r.json();
  document.getElementById("status").textContent = JSON.stringify(j, null, 2);
}
setInterval(refreshStatus, 1000);
refreshStatus();

const log = document.getElementById("log");
const es = new EventSource("/api/events");
es.onmessage = (e) => {
  // e.data should be a JSON string
  log.value += e.data + "\n";
  log.scrollTop = log.scrollHeight;
};
</script>
</body>
</html>
```

---

## 12. 代码组织（建议）

```
project/
  app.py                 # FastAPI 入口 + 路由 + SSE
  worker.py              # 主循环 orchestrator
  prefix_pool.py         # PrefixPool
  expander.py            # Ollama top-k 扩展/beam search
  voters/
    base.py              # PinyinModel 接口
    ollama_gemma.py      # 本地 gemma 拼音标注
    cloud_x.py           # 云模型 X（可选）
    cloud_y.py           # 云模型 Y（可选）
  normalize.py           # 拼音 normalize
  storage.py             # JSONL + prefix_state 落盘
  static/
    index.html
  data/
    seed_chars.txt
    disagreements.jsonl
    prefix_state.json
  requirements.txt
  .env.example
```

---

## 13. 配置项（.env.example）

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma3:1b   # 或 gemma:1b（若你本地有）
PREFIX_BATCH_SIZE=64
TOPK_MODE=2              # 1 or 2
MAX_STEPS=6
BEAM_WIDTH=16
MAX_PREFIX_CHARS=6

DISAGREE_BOOST=5.0
BOOST_HALF_LIFE_SEC=600

DISK_FLUSH_INTERVAL_SEC=10
DISK_FLUSH_EVERY_N=50

# Cloud providers (optional)
CLOUD_X_API_KEY=...
CLOUD_Y_API_KEY=...
```

---

## 14. 验收标准（Acceptance Criteria）

1. 启动后端后，打开网页能看到状态区与一个只追加输出的分歧文本区。
2. 点击 Start 后开始跑：

   * prefix 被抽样
   * 通过 Ollama 拉到 top-k token 并生成 candidates
   * 调用 ≥2 个“拼音模型”（至少包含本地 gemma + 一个 stub/cloud）
3. 只有当 votes 不一致时：

   * 前端文本区出现该条记录
   * `data/disagreements.jsonl` 增长
4. 某 prefix 触发 disagreement 后：

   * 在接下来若干轮里它被抽到的频率明显上升（可从 status 统计观察）
5. Stop 后：

   * worker 停止产生新事件
   * 允许手动 Flush 并保持数据一致性

---

## 15. 我对需求的几个问题（但不影响先按默认跑起来）

1. **拼音输出格式**你更偏好哪种？

   * A. `zhong1 guo2 ren2`（音节空格 + 数字声调，最适合投票比对）
   * B. `zhōng guó rén`（变音符号声调，人类更易读但归一化更麻烦）
倾向 B。但这两个的格式差异，在比较时不算错。甚至分词也是不算错。

2. cloud 模型你希望接哪些：OpenAI / Google（Gemini）/ 其它？（SPEC 已做成可插拔，但需要你选 provider）
先接 ollama 的 cloud 模型。

3. “一大堆补全”的量级你预期是多少：

   * 每个 prefix 生成 16 条？64 条？（beam_width 与 max_steps 会决定成本）
64 吧。调试运行时可以少一点。

4. prefix 生长时，你希望“长度上限”按：

   * token 数（更贴近模型）
   * 还是汉字数（更直观）
token 数

5. 分歧定义是**“完全一致”**还是允许一些等价（如 `lü4` vs `lv4`）？（我默认会做 normalize 把它们视为等价）
be lax

如果你直接回答上面 1~2 个关键点（尤其是拼音格式与 cloud provider），实现就可以非常稳定地落地。

[1]: https://ollama.com/library/gemma "gemma"
[2]: https://docs.ollama.com/api/generate "Generate a response - Ollama"
[3]: https://ollama.com/library/gemma3%3A1b "gemma3:1b"

