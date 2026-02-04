#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_PINYIN_ALLOWED_RE = re.compile(r"[^a-z0-9 vü:/ ]+")


def normalize_pinyin(raw: str) -> str:
    s = raw.strip().lower()
    s = s.replace("u:", "v").replace("ü", "v")
    s = re.sub(r"\s+", " ", s)
    s = _PINYIN_ALLOWED_RE.sub("", s)
    return s.strip()


def _dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        out.append(it)
    return out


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


class PinyinVoter:
    def __init__(self, models: Sequence[PinyinModel]) -> None:
        if len(models) < 2:
            raise ValueError("need at least 2 models to vote")
        self._models = list(models)

    def vote(self, text: str) -> Tuple[bool, List[dict], Dict[str, List[str]]]:
        votes: List[dict] = []
        clusters: Dict[str, List[str]] = {}
        for m in self._models:
            raw = m.pinyin(text)
            norm = normalize_pinyin(raw)
            votes.append({"model": m.name, "raw": raw, "norm": norm})
            clusters.setdefault(norm, []).append(m.name)
        consensus = len(clusters) == 1
        return consensus, votes, clusters


DEFAULT_SEEDS = list("中国人我你他她它的一是在不了有和大上个中来为这")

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
    args = ap.parse_args(argv)

    rng = random.Random(args.random_seed)

    seeds = _load_seeds(args.seed_file)
    char_bank = _load_char_bank(args.char_bank_file)

    pool = PrefixPool(
        new_prefix_base_w=args.new_prefix_base_w,
        disagree_boost=args.disagree_boost,
        boost_half_life_sec=args.boost_half_life_sec,
    )
    pool.add_seeds(seeds)

    expander = ToyExpander(
        char_bank=char_bank,
        candidates_per_prefix=args.candidates_per_prefix,
        min_suffix_len=args.min_suffix_len,
        max_suffix_len=args.max_suffix_len,
    )

    voter = PinyinVoter(
        [
            MappingPinyinModel("rule_common", _BASE_PINYIN),
            MappingPinyinModel("rule_alt", _ALT_PINYIN),
        ]
    )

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

            for prefix in sampled:
                st = pool.get(prefix)
                if st is not None:
                    st.seen += 1
                    st.expanded += 1

                candidates = expander.expand(prefix, rng=rng)
                total_candidates += len(candidates)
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
                f"candidates={args.candidates_per_prefix * len(sampled)} "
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

