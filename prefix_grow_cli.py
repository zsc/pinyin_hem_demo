#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_PINYIN_ALLOWED_RE = re.compile(r"[^a-z0-9 v:/ ]+")

_DIACRITIC_TONE_MAP: Dict[str, Tuple[str, str]] = {
    "ā": ("a", "1"),
    "á": ("a", "2"),
    "ǎ": ("a", "3"),
    "à": ("a", "4"),
    "ē": ("e", "1"),
    "é": ("e", "2"),
    "ě": ("e", "3"),
    "è": ("e", "4"),
    "ī": ("i", "1"),
    "í": ("i", "2"),
    "ǐ": ("i", "3"),
    "ì": ("i", "4"),
    "ō": ("o", "1"),
    "ó": ("o", "2"),
    "ǒ": ("o", "3"),
    "ò": ("o", "4"),
    "ū": ("u", "1"),
    "ú": ("u", "2"),
    "ǔ": ("u", "3"),
    "ù": ("u", "4"),
    "ǖ": ("v", "1"),
    "ǘ": ("v", "2"),
    "ǚ": ("v", "3"),
    "ǜ": ("v", "4"),
    "ü": ("v", ""),
    "ń": ("n", "2"),
    "ň": ("n", "3"),
    "ǹ": ("n", "4"),
    "ḿ": ("m", "2"),
}


def normalize_pinyin(raw: str) -> str:
    s = raw.strip().lower()
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("u:", "v")
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""

    parts = s.split(" ")
    merged: List[str] = []
    for p in parts:
        if p in {"1", "2", "3", "4", "5"} and merged and not merged[-1][-1:].isdigit():
            merged[-1] = merged[-1] + p
        else:
            merged.append(p)

    norm_parts: List[str] = []
    for p in merged:
        tone: Optional[str] = None
        out_chars: List[str] = []
        for ch in p:
            mapped = _DIACRITIC_TONE_MAP.get(ch)
            if mapped is not None:
                base, t = mapped
                out_chars.append(base)
                if t:
                    tone = t
                continue
            out_chars.append(ch)
        out = "".join(out_chars)
        out = out.replace("ü", "v")
        out = unicodedata.normalize("NFD", out)
        out = "".join(ch for ch in out if unicodedata.category(ch) != "Mn")
        if tone is not None and not any(ch in "12345" for ch in out):
            out = out + tone
        out = _PINYIN_ALLOWED_RE.sub("", out)
        out = out.strip()
        if out:
            norm_parts.append(out)

    return " ".join(norm_parts)


def _dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        out.append(it)
    return out


def _post_json(url: str, payload: Dict[str, Any], *, timeout_sec: float) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        raise RuntimeError(f"HTTP {e.code} from {url}: {err_body[:2000]}") from e
    except Exception as e:
        raise RuntimeError(f"request to {url} failed: {e}") from e

    try:
        out = json.loads(body)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"invalid JSON from {url}: {body[:2000]}") from e
    if not isinstance(out, dict):
        raise RuntimeError(f"unexpected JSON from {url}: expected object, got {type(out).__name__}")
    return out


def _post_json_lines(url: str, payload: Dict[str, Any], *, timeout_sec: float) -> Iterable[Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout_sec)
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        raise RuntimeError(f"HTTP {e.code} from {url}: {err_body[:2000]}") from e
    except Exception as e:
        raise RuntimeError(f"request to {url} failed: {e}") from e

    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                out = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(out, dict):
                yield out


class OllamaClient:
    def __init__(self, *, base_url: str, timeout_sec: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        stream: bool = False,
        raw: bool = False,
        options: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": stream}
        if raw:
            payload["raw"] = True
        if options is not None:
            payload["options"] = options
        if extra:
            payload.update(extra)
        return _post_json(f"{self._base_url}/api/generate", payload, timeout_sec=self._timeout_sec)

    def chat(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        stream: bool = False,
        options: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        if options is not None:
            payload["options"] = options
        if extra:
            payload.update(extra)
        return _post_json(f"{self._base_url}/api/chat", payload, timeout_sec=self._timeout_sec)

    def generate_stream(
        self,
        *,
        model: str,
        prompt: str,
        raw: bool = False,
        options: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Iterable[Dict[str, Any]]:
        payload: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": True}
        if raw:
            payload["raw"] = True
        if options is not None:
            payload["options"] = options
        if extra:
            payload.update(extra)
        return _post_json_lines(f"{self._base_url}/api/generate", payload, timeout_sec=self._timeout_sec)


@dataclass
class PrefixState:
    text: str
    base_w: float = 1.0
    boost: float = 0.0
    last_boost_ts: float = 0.0
    seen: int = 0
    expanded: int = 0
    disagreements: int = 0

    def weight(self, now: float, half_life_sec: float) -> float:
        base = max(0.0, self.base_w)
        if self.boost <= 0:
            return base
        if self.last_boost_ts <= 0 or half_life_sec <= 0:
            return base + self.boost
        dt = max(0.0, now - self.last_boost_ts)
        decay = math.exp(-dt * math.log(2) / half_life_sec)
        return base + self.boost * decay


class PrefixPool:
    def __init__(
        self,
        *,
        new_prefix_base_w: float,
        disagree_boost: float,
        boost_half_life_sec: float,
    ) -> None:
        self._states: Dict[str, PrefixState] = {}
        self._new_prefix_base_w = new_prefix_base_w
        self._disagree_boost = disagree_boost
        self._boost_half_life_sec = boost_half_life_sec

    def __len__(self) -> int:
        return len(self._states)

    def get(self, prefix: str) -> Optional[PrefixState]:
        return self._states.get(prefix)

    def add(self, prefix: str, *, base_w: Optional[float] = None) -> None:
        p = prefix.strip()
        if not p:
            return
        st = self._states.get(p)
        if st is None:
            self._states[p] = PrefixState(text=p, base_w=base_w if base_w is not None else self._new_prefix_base_w)
            return
        if base_w is not None:
            st.base_w = max(st.base_w, base_w)

    def add_seeds(self, seeds: Iterable[str]) -> None:
        for s in seeds:
            self.add(s, base_w=1.0)

    def boost(self, prefix: str, *, now: float) -> None:
        st = self._states.get(prefix)
        if st is None:
            return
        st.boost += self._disagree_boost
        st.last_boost_ts = now
        st.disagreements += 1

    def sample(self, *, n: int, rng: random.Random, now: float) -> List[str]:
        if n <= 0:
            return []
        population = list(self._states.values())
        if not population:
            return []

        weights = [st.weight(now, self._boost_half_life_sec) for st in population]
        if sum(weights) <= 0:
            weights = []

        picked: List[str] = []
        picked_set: set[str] = set()

        max_draws = max(n * 20, len(population) * 2)
        draws = 0
        while len(picked) < n and draws < max_draws:
            draws += 1
            st = rng.choice(population) if not weights else rng.choices(population, weights=weights, k=1)[0]
            if st.text in picked_set:
                continue
            picked_set.add(st.text)
            picked.append(st.text)
        return picked

    def grow_from_candidate(self, candidate: str, *, max_prefix_chars: int) -> int:
        before = len(self._states)
        max_len = min(max_prefix_chars, len(candidate))
        for l in range(2, max_len + 1):
            self.add(candidate[:l], base_w=self._new_prefix_base_w)
        return len(self._states) - before


class ToyExpander:
    def __init__(
        self,
        *,
        char_bank: Sequence[str],
        candidates_per_prefix: int,
        min_suffix_len: int,
        max_suffix_len: int,
    ) -> None:
        if min_suffix_len <= 0 or max_suffix_len <= 0:
            raise ValueError("suffix len must be positive")
        if min_suffix_len > max_suffix_len:
            raise ValueError("min_suffix_len must be <= max_suffix_len")
        self._char_bank = list(char_bank)
        self._candidates_per_prefix = candidates_per_prefix
        self._min_suffix_len = min_suffix_len
        self._max_suffix_len = max_suffix_len

    def expand(self, prefix: str, *, rng: random.Random) -> List[str]:
        want = max(0, self._candidates_per_prefix)
        if want == 0:
            return []

        out: List[str] = []
        seen: set[str] = set()
        budget = want * 10
        for _ in range(budget):
            if len(out) >= want:
                break
            suffix_len = rng.randint(self._min_suffix_len, self._max_suffix_len)
            suffix = "".join(rng.choice(self._char_bank) for _ in range(suffix_len))
            cand = prefix + suffix
            if cand in seen:
                continue
            seen.add(cand)
            out.append(cand)
        return out


@dataclass(frozen=True)
class _BeamItem:
    text: str
    score: float


class OllamaTopKExpander:
    def __init__(
        self,
        *,
        client: OllamaClient,
        model: str,
        topk: int,
        max_steps: int,
        beam_width: int,
        max_candidates: int,
        temperature: float,
    ) -> None:
        if topk <= 0:
            raise ValueError("topk must be > 0")
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0")
        if beam_width <= 0:
            raise ValueError("beam_width must be > 0")
        if max_candidates <= 0:
            raise ValueError("max_candidates must be > 0")
        self._client = client
        self._model = model
        self._topk = topk
        self._max_steps = max_steps
        self._beam_width = beam_width
        self._max_candidates = max_candidates
        self._temperature = temperature

    @staticmethod
    def _clean_token(token: str) -> str:
        return token.replace("▁", "")

    @staticmethod
    def _is_stop_token(token: str) -> bool:
        if not token:
            return True
        if "\n" in token or "\r" in token:
            return True
        if token.strip() == "":
            return True
        return False

    def _next_token_topk(self, prompt: str) -> List[Tuple[str, float]]:
        stream = self._client.generate_stream(
            model=self._model,
            prompt=prompt,
            raw=True,
            # NOTE: Ollama 0.15.4 does not stream token chunks when num_predict=1.
            # Use 2 and only consume the first token's logprobs.
            options={"num_predict": 2, "temperature": self._temperature},
            extra={"logprobs": True, "top_logprobs": self._topk},
        )
        for data in stream:
            logprobs = data.get("logprobs")
            if isinstance(logprobs, list) and logprobs:
                lp0 = logprobs[0]
                if isinstance(lp0, dict):
                    top = lp0.get("top_logprobs")
                    if isinstance(top, list) and top:
                        out: List[Tuple[str, float]] = []
                        for t in top:
                            if not isinstance(t, dict):
                                continue
                            tok = t.get("token")
                            lp = t.get("logprob")
                            if not isinstance(tok, str):
                                continue
                            if not isinstance(lp, (int, float)):
                                continue
                            out.append((tok, float(lp)))
                        if out:
                            return out
                    tok = lp0.get("token")
                    lp = lp0.get("logprob")
                    if isinstance(tok, str) and isinstance(lp, (int, float)):
                        return [(tok, float(lp))]
            resp = data.get("response")
            if isinstance(resp, str) and resp:
                return [(resp, 0.0)]
            if data.get("done") is True:
                break
        return []

    def expand(self, prefix: str, *, rng: Optional[random.Random] = None) -> List[str]:
        beam: List[_BeamItem] = [_BeamItem(text=prefix, score=0.0)]
        for _ in range(self._max_steps):
            expanded: List[_BeamItem] = []
            for item in beam:
                for tok, lp in self._next_token_topk(item.text):
                    cleaned = self._clean_token(tok)
                    if self._is_stop_token(cleaned):
                        continue
                    expanded.append(_BeamItem(text=item.text + cleaned, score=item.score + lp))
            if not expanded:
                break
            expanded.sort(key=lambda b: b.score, reverse=True)
            beam = expanded[: self._beam_width]

        cands = [b.text for b in beam if b.text != prefix]
        return _dedupe_keep_order(cands)[: self._max_candidates]


class PinyinModel:
    def __init__(self, name: str) -> None:
        self.name = name

    def pinyin(self, text: str) -> str:
        raise NotImplementedError


class MappingPinyinModel(PinyinModel):
    def __init__(self, name: str, mapping: Dict[str, str], *, unknown: str = "unk5") -> None:
        super().__init__(name)
        self._mapping = dict(mapping)
        self._unknown = unknown

    def pinyin(self, text: str) -> str:
        syllables: List[str] = []
        for ch in text:
            if ch.isspace():
                continue
            syllables.append(self._mapping.get(ch, self._unknown))
        return " ".join(syllables)


_PINYIN_PROMPT_TEMPLATE = """你是一个汉语拼音标注器。
请为下面的中文字符串标注标准汉语拼音（普通话），输出规则：
1) 只输出拼音，不要解释
2) 拼音小写
3) 每个汉字一个拼音音节，用空格分隔
4) 声调用数字1-5表示（轻声用5）
输入：{TEXT}
输出：
"""


class OllamaPinyinModel(PinyinModel):
    def __init__(
        self,
        name: str,
        *,
        client: OllamaClient,
        model: str,
        temperature: float,
        num_predict: int,
    ) -> None:
        super().__init__(name)
        self._client = client
        self._model = model
        self._temperature = temperature
        self._num_predict = num_predict
        self._cache: Dict[str, str] = {}

    def pinyin(self, text: str) -> str:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个汉语拼音标注器。\n"
                    "只输出拼音，不要解释。\n"
                    "输出必须是：小写 + 数字声调1-5（轻声5）+ 音节之间用空格分隔。\n"
                    "示例：输入：中国人 输出：zhong1 guo2 ren2\n"
                    "如果输入包含非中文字符，请忽略它们。\n"
                    "如果你无法确定某个字的读音，请输出最常见读音。"
                ),
            },
            {"role": "user", "content": f"输入：{text}\n输出："},
        ]
        data = self._client.chat(
            model=self._model,
            messages=messages,
            stream=False,
            options={"temperature": self._temperature, "num_predict": self._num_predict},
        )
        msg = data.get("message")
        out = msg.get("content", "") if isinstance(msg, dict) else ""
        out = str(out).strip()
        if "\n" in out:
            out = out.splitlines()[0].strip()
        self._cache[text] = out
        return out


class PinyinVoter:
    def __init__(self, models: Sequence[PinyinModel]) -> None:
        if len(models) < 2:
            raise ValueError("need at least 2 models to vote")
        self._models = list(models)

    def vote(self, text: str) -> Tuple[bool, List[dict], Dict[str, List[str]]]:
        votes: List[dict] = []
        clusters: Dict[str, List[str]] = {}
        for m in self._models:
            try:
                raw = m.pinyin(text)
            except Exception as e:
                raw = f"[error] {type(e).__name__}: {e}"
            norm = normalize_pinyin(raw)
            votes.append({"model": m.name, "raw": raw, "norm": norm})
            clusters.setdefault(norm, []).append(m.name)
        consensus = len(clusters) == 1
        return consensus, votes, clusters


DEFAULT_SEEDS = list("中国人我你他她它的一是在不了有和大上个中来为这重行长乐着地得还难")

# Heavily weight polyphonic characters to force disagreements during the demo.
DEFAULT_CHAR_BANK = list(
    "的一是在不了有和人中国大上个来为这要会说看去"
    "重重重行行行长长长乐乐乐着着着地地地得得得还还还难难难"
)

# Minimal, deterministic “pinyin models” so the demo works offline and still finds disagreements.
_BASE_PINYIN = {
    "中": "zhong1",
    "国": "guo2",
    "人": "ren2",
    "我": "wo3",
    "你": "ni3",
    "他": "ta1",
    "她": "ta1",
    "它": "ta1",
    "的": "de5",
    "一": "yi1",
    "是": "shi4",
    "在": "zai4",
    "不": "bu4",
    "了": "le5",
    "有": "you3",
    "和": "he2",
    "大": "da4",
    "上": "shang4",
    "个": "ge4",
    "来": "lai2",
    "为": "wei4",
    "这": "zhe4",
    "要": "yao4",
    "会": "hui4",
    "说": "shuo1",
    "看": "kan4",
    "去": "qu4",
    "重": "zhong4",
    "行": "xing2",
    "长": "chang2",
    "乐": "le4",
    "着": "zhe5",
    "地": "di4",
    "得": "de2",
    "还": "hai2",
    "难": "nan2",
}

_ALT_PINYIN = dict(_BASE_PINYIN)
_ALT_PINYIN.update(
    {
        "重": "chong2",
        "行": "hang2",
        "长": "zhang3",
        "乐": "yue4",
        "着": "zhao2",
        "地": "de5",
        "得": "dei3",
        "还": "huan2",
        "难": "nan4",
    }
)


def _load_seeds(seed_file: Optional[str]) -> List[str]:
    if not seed_file:
        return list(DEFAULT_SEEDS)

    path = Path(seed_file)
    if not path.exists():
        raise FileNotFoundError(f"seed file not found: {path}")

    seeds: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        seeds.append(line[:1])
    return _dedupe_keep_order(seeds)


def _load_char_bank(char_bank_file: Optional[str]) -> List[str]:
    if not char_bank_file:
        return list(DEFAULT_CHAR_BANK)

    path = Path(char_bank_file)
    if not path.exists():
        raise FileNotFoundError(f"char bank file not found: {path}")

    chars: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        chars.extend(list(line))
    if not chars:
        raise ValueError(f"char bank file empty: {path}")
    return chars


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Command-line demo: prefix pool grows over iterations and logs pinyin vote disagreements.",
    )
    ap.add_argument("--iters", type=int, default=5, help="iterations to run")
    ap.add_argument("--batch-size", type=int, default=32, help="prefixes sampled per iteration")
    ap.add_argument("--candidates-per-prefix", type=int, default=8, help="candidates generated per prefix")
    ap.add_argument("--min-suffix-len", type=int, default=1, help="min random suffix length")
    ap.add_argument("--max-suffix-len", type=int, default=4, help="max random suffix length")
    ap.add_argument("--max-prefix-chars", type=int, default=6, help="max prefix length in pool")
    ap.add_argument("--new-prefix-base-w", type=float, default=0.2, help="base weight for newly grown prefixes")
    ap.add_argument("--disagree-boost", type=float, default=5.0, help="boost added when a prefix yields disagreement")
    ap.add_argument("--boost-half-life-sec", type=float, default=600.0, help="boost decay half-life in seconds")
    ap.add_argument("--seed-file", type=str, default=None, help="optional: file with one seed per line")
    ap.add_argument("--char-bank-file", type=str, default=None, help="optional: file with characters to sample as suffix")
    ap.add_argument("--out-jsonl", type=str, default="data/disagreements.jsonl", help="where to append disagreements")
    ap.add_argument("--random-seed", type=int, default=0, help="rng seed")
    ap.add_argument("--min-disagreements", type=int, default=5, help="warn/exit nonzero if fewer found")
    ap.add_argument("--quiet", action="store_true", help="suppress per-disagreement printing")
    ap.add_argument("--expander-mode", type=str, default="toy", choices=["toy", "ollama"], help="candidate expander")
    ap.add_argument("--pinyin-mode", type=str, default="mock", choices=["mock", "ollama"], help="pinyin models")
    ap.add_argument("--ollama-base-url", type=str, default="http://localhost:11434", help="Ollama base URL")
    ap.add_argument("--ollama-timeout-sec", type=float, default=60.0, help="Ollama HTTP timeout")
    ap.add_argument("--ollama-expand-model", type=str, default="gemma3:1b", help="model used for top-k expansion")
    ap.add_argument("--expand-topk", type=int, default=2, help="top-k next tokens for expansion")
    ap.add_argument("--expand-max-steps", type=int, default=6, help="max expansion token steps")
    ap.add_argument("--expand-beam-width", type=int, default=16, help="beam width for expansion")
    ap.add_argument("--expand-temperature", type=float, default=0.0, help="expansion temperature")
    ap.add_argument(
        "--ollama-pinyin-models",
        type=str,
        default="gemma3:1b,gemma3:4b",
        help="comma-separated Ollama models for pinyin voting",
    )
    ap.add_argument("--pinyin-temperature", type=float, default=0.0, help="pinyin model temperature")
    ap.add_argument("--pinyin-num-predict", type=int, default=128, help="max tokens for pinyin output")
    args = ap.parse_args(argv)

    rng = random.Random(args.random_seed)

    seeds = _load_seeds(args.seed_file)
    char_bank = _load_char_bank(args.char_bank_file) if args.expander_mode == "toy" else []

    pool = PrefixPool(
        new_prefix_base_w=args.new_prefix_base_w,
        disagree_boost=args.disagree_boost,
        boost_half_life_sec=args.boost_half_life_sec,
    )
    pool.add_seeds(seeds)

    ollama: Optional[OllamaClient] = None
    if args.expander_mode == "ollama" or args.pinyin_mode == "ollama":
        ollama = OllamaClient(base_url=args.ollama_base_url, timeout_sec=args.ollama_timeout_sec)

    if args.expander_mode == "toy":
        expander: Any = ToyExpander(
            char_bank=char_bank,
            candidates_per_prefix=args.candidates_per_prefix,
            min_suffix_len=args.min_suffix_len,
            max_suffix_len=args.max_suffix_len,
        )
    else:
        if ollama is None:
            raise RuntimeError("internal: ollama client not initialized")
        expander = OllamaTopKExpander(
            client=ollama,
            model=args.ollama_expand_model,
            topk=args.expand_topk,
            max_steps=args.expand_max_steps,
            beam_width=args.expand_beam_width,
            max_candidates=args.candidates_per_prefix,
            temperature=args.expand_temperature,
        )

    if args.pinyin_mode == "mock":
        voter = PinyinVoter(
            [
                MappingPinyinModel("rule_common", _BASE_PINYIN),
                MappingPinyinModel("rule_alt", _ALT_PINYIN),
            ]
        )
    else:
        if ollama is None:
            raise RuntimeError("internal: ollama client not initialized")
        model_names = [m.strip() for m in args.ollama_pinyin_models.split(",") if m.strip()]
        if len(model_names) < 2:
            raise ValueError("--ollama-pinyin-models must contain at least 2 models")
        models: List[PinyinModel] = []
        for m in model_names:
            models.append(
                OllamaPinyinModel(
                    f"ollama:{m}",
                    client=ollama,
                    model=m,
                    temperature=args.pinyin_temperature,
                    num_predict=args.pinyin_num_predict,
                )
            )
        voter = PinyinVoter(models)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    disagreements_found = 0
    total_candidates = 0

    with out_path.open("a", encoding="utf-8") as f:
        for it in range(1, max(0, args.iters) + 1):
            now = time.time()
            sampled = pool.sample(n=args.batch_size, rng=rng, now=now)

            grown_this_iter = 0
            disagree_this_iter = 0
            candidates_this_iter = 0

            for prefix in sampled:
                st = pool.get(prefix)
                if st is not None:
                    st.seen += 1
                    st.expanded += 1

                candidates = expander.expand(prefix, rng=rng)
                total_candidates += len(candidates)
                candidates_this_iter += len(candidates)
                for cand in candidates:
                    consensus, votes, clusters = voter.vote(cand)
                    grown_this_iter += pool.grow_from_candidate(cand, max_prefix_chars=args.max_prefix_chars)

                    if consensus:
                        continue
                    disagreements_found += 1
                    disagree_this_iter += 1
                    pool.boost(prefix, now=now)

                    event = {
                        "ts": _utc_now_iso(),
                        "iteration": it,
                        "prefix": prefix,
                        "candidate": cand,
                        "config": {
                            "expander_mode": args.expander_mode,
                            "pinyin_mode": args.pinyin_mode,
                            "ollama_expand_model": args.ollama_expand_model if args.expander_mode == "ollama" else None,
                            "ollama_pinyin_models": args.ollama_pinyin_models if args.pinyin_mode == "ollama" else None,
                            "expand_topk": args.expand_topk if args.expander_mode == "ollama" else None,
                            "expand_max_steps": args.expand_max_steps if args.expander_mode == "ollama" else None,
                            "expand_beam_width": args.expand_beam_width if args.expander_mode == "ollama" else None,
                        },
                        "votes": votes,
                        "decision": {"consensus": False, "clusters": clusters},
                    }
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
                    f.flush()
                    if not args.quiet:
                        print(
                            f"[disagree] iter={it} prefix={prefix!r} cand={cand!r} clusters={clusters}",
                            flush=True,
                        )

            print(
                f"[iter] {it}/{args.iters} pool={len(pool)} sampled={len(sampled)} "
                f"candidates={candidates_this_iter} "
                f"grown+={grown_this_iter} disagree+={disagree_this_iter} total_disagree={disagreements_found}",
                flush=True,
            )

    if disagreements_found < args.min_disagreements:
        print(
            f"[warn] only found {disagreements_found} disagreements (< {args.min_disagreements}). "
            f"Try increasing --iters/--batch-size/--candidates-per-prefix or use a char bank with polyphonic chars.",
            flush=True,
        )
        return 2

    print(
        f"[done] iters={args.iters} pool={len(pool)} total_candidates={total_candidates} "
        f"disagreements={disagreements_found} out={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
