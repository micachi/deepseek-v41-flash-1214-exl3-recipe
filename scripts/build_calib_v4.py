#!/usr/bin/env python3
"""Build calib-v4 calibration token dataset (~1,215,188 tokens, V4.1 chat format)
matching jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw:

Mix:
- 24% code (Magicoder-OSS-Instruct-75K + OpenThoughts-114k code)
- 24% math+science thinking (OpenR1-Math-220k + Mixture-of-Thoughts science across 4 effort levels)
- 30% tool calls (Hermes function calling + Glaive function calling v2)
-  9% chat (UltraChat 200k)
-  5% wikitext-103
-  4% web (FineWeb-Edu streaming)
-  4% multilingual (Aya / C4 multilingual streaming)

Uses /srv/models/dsv41-1214-src/encoding/encoding.py (encode_messages + tokenize_prompt)
with the exact DeepSeek-V4.1-Flash-1214 fast tokenizer.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Iterable

import torch
from datasets import load_dataset
from tokenizers import Tokenizer


class _FastTokWrap:
    def __init__(self, tok_json: Path) -> None:
        self.backend_tokenizer = Tokenizer.from_file(str(tok_json))

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

SRC_DIR = Path("/srv/models/dsv41-1214-src")
OUT_PATH = Path("/srv/models/dsv41-1214-quant-work/calib_v4_1214.pt")

sys.path.insert(0, str(SRC_DIR / "encoding"))
from encoding import encode_messages, tokenize_prompt  # type: ignore

TOTAL_TOKENS_TARGET = 1_215_188
MAX_SEQ_LEN = 2048
MIN_SEQ_LEN = 256
SEED = 42

EFFORT_LEVELS = (25, 50, 75, 100)


def _encode_chat(
    tokenizer,
    messages: list[dict],
    thinking_mode: str = "chat",
    reasoning_effort: int | str = 75,
    tools: list[dict] | None = None,
) -> list[int]:
    try:
        kwargs = {
            "thinking_mode": thinking_mode,
            "reasoning_effort": reasoning_effort,
            "return_multi_modal_data": False,
        }
        if tools:
            kwargs["tools"] = tools
        prompt = encode_messages(messages, **kwargs)
        ids = tokenize_prompt(prompt, tokenizer)
        return list(ids)
    except Exception:
        # Fallback: plain chat text if a malformed dataset row breaks strict schema
        text = "\n\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        return tokenizer.encode(text, add_special_tokens=True)


def _encode_raw_text(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=True)


def _collect_bucket(
    name: str,
    target_tokens: int,
    gen: Iterable[list[int]],
) -> list[list[int]]:
    seqs: list[list[int]] = []
    acc = 0
    for ids in gen:
        if not ids:
            continue
        if len(ids) > MAX_SEQ_LEN:
            ids = ids[:MAX_SEQ_LEN]
        if len(ids) < MIN_SEQ_LEN:
            continue
        if acc + len(ids) > target_tokens + MAX_SEQ_LEN:
            rem = target_tokens - acc
            if rem >= MIN_SEQ_LEN:
                seqs.append(ids[:rem])
                acc += rem
            break
        seqs.append(ids)
        acc += len(ids)
        if acc >= target_tokens:
            break
    print(f"[calib-v4] bucket={name:14s} target={target_tokens:7d} got={acc:7d} seqs={len(seqs)}", flush=True)
    return seqs


def iter_code(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    ds1 = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
    for i, row in enumerate(ds1):
        prob = row.get("problem", "")
        sol = row.get("solution", "")
        if not prob or not sol:
            continue
        msgs = [
            {"role": "system", "content": "You are an expert software engineer."},
            {"role": "user", "content": prob},
            {"role": "assistant", "content": sol},
        ]
        yield _encode_chat(tokenizer, msgs, thinking_mode="chat")
        if i > 3000:
            break


def iter_math_science_thinking(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    # OpenR1-Math-220k + Mixture-of-Thoughts science across 4 effort levels
    sources = [
        ("open-r1/OpenR1-Math-220k", "default"),
        ("open-r1/Mixture-of-Thoughts", "science"),
    ]
    iters = []
    for repo, cfg in sources:
        try:
            ds = load_dataset(repo, cfg, split="train", streaming=True)
            iters.append((repo, iter(ds)))
        except Exception as e:
            print(f"[calib-v4] warn: could not stream {repo}/{cfg}: {e}", flush=True)

    idx = 0
    while iters:
        repo, it = iters[idx % len(iters)]
        idx += 1
        try:
            row = next(it)
        except StopIteration:
            iters.pop((idx - 1) % len(iters))
            continue

        effort = EFFORT_LEVELS[idx % len(EFFORT_LEVELS)]
        if "messages" in row and isinstance(row["messages"], list):
            msgs = []
            for m in row["messages"]:
                role = m.get("role", "user")
                content = m.get("content", "")
                if role == "assistant" and "<think>" in content and "</think>" in content:
                    think = content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
                    ans = content.split("</think>", 1)[1].strip()
                    msgs.append({"role": "assistant", "reasoning_content": think, "content": ans})
                else:
                    msgs.append({"role": role, "content": content})
            if msgs:
                yield _encode_chat(tokenizer, msgs, thinking_mode="thinking", reasoning_effort=effort)
        else:
            q = row.get("problem") or row.get("question") or ""
            gens = row.get("generations") or []
            ans = gens[0] if gens else (row.get("solution") or "")
            if not q or not ans:
                continue
            if "<think>" in ans and "</think>" in ans:
                think = ans.split("<think>", 1)[1].split("</think>", 1)[0].strip()
                final = ans.split("</think>", 1)[1].strip()
                msgs = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "reasoning_content": think, "content": final},
                ]
            else:
                msgs = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "reasoning_content": ans[:1200], "content": ans},
                ]
            yield _encode_chat(tokenizer, msgs, thinking_mode="thinking", reasoning_effort=effort)


def iter_tool_calls(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    sources = [
        ("NousResearch/hermes-function-calling-v1", "func_calling"),
        ("glaiveai/glaive-function-calling-v2", None),
    ]
    for repo, cfg in sources:
        try:
            ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
        except Exception as e:
            print(f"[calib-v4] warn: could not stream {repo}: {e}", flush=True)
            continue
        for row in ds:
            if "conversations" in row and isinstance(row["conversations"], list):
                msgs = []
                for turn in row["conversations"]:
                    frm = turn.get("from", "human")
                    val = turn.get("value", "")
                    role = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}.get(frm, "user")
                    msgs.append({"role": role, "content": val})
                if msgs:
                    yield _encode_chat(tokenizer, msgs, thinking_mode="chat")
            elif "system" in row and "chat" in row:
                sys_txt = row["system"]
                chat_txt = row["chat"]
                msgs = [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": chat_txt[:1500]},
                    {"role": "assistant", "content": chat_txt[1500:3500] or chat_txt},
                ]
                yield _encode_chat(tokenizer, msgs, thinking_mode="chat")


def iter_chat(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for row in ds:
        msgs = row.get("messages") or []
        if msgs:
            yield _encode_chat(tokenizer, msgs, thinking_mode="chat")


def iter_wikitext(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    buf = []
    for row in ds:
        t = (row.get("text") or "").strip()
        if not t:
            continue
        buf.append(t)
        if sum(len(x) for x in buf) >= 4000:
            yield _encode_raw_text(tokenizer, "\n\n".join(buf))
            buf.clear()


def iter_web(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds:
        t = (row.get("text") or "").strip()
        if len(t) >= 800:
            yield _encode_raw_text(tokenizer, t[:9000])


def iter_multilingual(tokenizer, rng: random.Random) -> Iterable[list[int]]:
    try:
        ds = load_dataset("CohereForAI/aya_dataset", split="train", streaming=True)
        for row in ds:
            inp = row.get("inputs", "")
            tgt = row.get("targets", "")
            if inp and tgt:
                msgs = [
                    {"role": "user", "content": inp},
                    {"role": "assistant", "content": tgt},
                ]
                yield _encode_chat(tokenizer, msgs, thinking_mode="chat")
    except Exception as e:
        print(f"[calib-v4] warn: aya_dataset unavailable ({e}), falling back to mc4/wikipedia", flush=True)
        ds = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
        for row in ds:
            t = (row.get("text") or "").strip()
            if len(t) >= 800:
                yield _encode_raw_text(tokenizer, t[:9000])


def main() -> None:
    rng = random.Random(SEED)
    tokenizer = _FastTokWrap(SRC_DIR / "tokenizer.json")

    buckets = [
        ("code", int(TOTAL_TOKENS_TARGET * 0.24), iter_code(tokenizer, rng)),
        ("math_science", int(TOTAL_TOKENS_TARGET * 0.24), iter_math_science_thinking(tokenizer, rng)),
        ("tool_calls", int(TOTAL_TOKENS_TARGET * 0.30), iter_tool_calls(tokenizer, rng)),
        ("chat", int(TOTAL_TOKENS_TARGET * 0.09), iter_chat(tokenizer, rng)),
        ("wikitext", int(TOTAL_TOKENS_TARGET * 0.05), iter_wikitext(tokenizer, rng)),
        ("web", int(TOTAL_TOKENS_TARGET * 0.04), iter_web(tokenizer, rng)),
        ("multilingual", int(TOTAL_TOKENS_TARGET * 0.04), iter_multilingual(tokenizer, rng)),
    ]

    all_seqs: list[list[int]] = []
    breakdown: dict[str, dict[str, int]] = {}
    for name, target, gen in buckets:
        seqs = _collect_bucket(name, target, gen)
        all_seqs.extend(seqs)
        breakdown[name] = {"seqs": len(seqs), "tokens": sum(len(s) for s in seqs)}

    rng.shuffle(all_seqs)
    total_tokens = sum(len(s) for s in all_seqs)
    h = hashlib.sha256()
    for s in all_seqs:
        h.update(torch.tensor(s, dtype=torch.int32).numpy().tobytes())
    sha = h.hexdigest()

    payload = {
        "name": "calib-v4-1214",
        "sequences": [torch.tensor(s, dtype=torch.int32) for s in all_seqs],
        "num_sequences": len(all_seqs),
        "total_tokens": total_tokens,
        "sha256": sha,
        "breakdown": breakdown,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, OUT_PATH)
    print(f"SAVED {OUT_PATH}: {len(all_seqs)} seqs, {total_tokens} tokens, sha256={sha}", flush=True)
    print(json.dumps(breakdown, indent=2), flush=True)


if __name__ == "__main__":
    main()
