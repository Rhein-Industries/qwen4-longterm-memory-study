"""Minimal self-contained Qwen4 chat template, thinking-span, HTTP, and retention helpers."""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_think_and_answer(text: str) -> tuple[str, str]:
    """Split a Qwen4 output into (thinking_trace, visible_answer)."""
    if "<think>" in text and "</think>" in text:
        parts = _THINK_RE.findall(text)
        ans = _THINK_RE.sub("", text).strip()
        return "\n".join(parts).strip(), ans
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        return pre.replace("<think>", "").strip(), post.strip()
    if "<think>" in text:
        _, rest = text.split("<think>", 1)
        return rest.strip(), ""
    return "", text.strip()


def _extract_full_text(resp: dict[str, Any]) -> tuple[str, str, str]:
    """Return (full_combined_text, think_text, answer_text) handling llama.cpp & SGLang formats."""
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "<think>" not in content:
        full = f"<think>\n{reasoning}\n</think>\n{content}".strip()
        return full, reasoning, content
    t_txt, a_txt = split_think_and_answer(content)
    return content, t_txt, a_txt


def _post_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 384,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    seed: int | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    effort = reasoning_effort or ("low" if enable_thinking else "off")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {
            "enable_thinking": bool(effort != "off"),
            "reasoning_effort": effort,
        },
    }
    if seed is not None:
        payload["seed"] = int(seed)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer empty"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _match_retention(answer: str, expected: str) -> bool:
    ans = answer.strip().lower()
    exp = expected.strip().lower()
    if exp in ans:
        return True
    clean_ans = re.sub(r"[`*.,!?;:\s]+", " ", ans).strip()
    clean_exp = re.sub(r"[`*.,!?;:\s]+", " ", exp).strip()
    return clean_exp in clean_ans


def _get_think_close_id(tokenizer) -> int | None:
    st = getattr(tokenizer, "special_tokens", None)
    if isinstance(st, dict) and "</think>" in st:
        return int(st["</think>"])
    try:
        tid = tokenizer.convert_tokens_to_ids("</think>")
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            return tid
    except Exception:
        pass
    return None


def _apply_qwen4_prompt(tokenizer, msgs: list[dict], *, thinking: bool) -> list[int]:
    try:
        out = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="low" if thinking else "off",
        )
    except TypeError:
        try:
            out = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=thinking
            )
        except TypeError:
            out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    return list(out["input_ids"] if hasattr(out, "input_ids") else out)


def decode_strip_thinking(tokenizer, token_ids: list[int], think_close_id: int | None = None) -> str:
    """Strip Qwen4 thinking span BEFORE skip_special_tokens=True (</think> is a special token!)."""
    ids = list(token_ids)
    tc_id = think_close_id if think_close_id is not None else _get_think_close_id(tokenizer)
    if tc_id is not None and tc_id in ids:
        last_pos = len(ids) - 1 - ids[::-1].index(tc_id)
        ids = ids[last_pos + 1 :]
    txt = tokenizer.decode(ids, skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    return txt


def encode_dual_mode_example(tokenizer, row: dict, max_len: int = 448) -> tuple[list[int], list[int]]:
    """Encode fast (reasoning_effort='off') or concise Short-CoT (reasoning_effort='low') Qwen4 examples."""
    thinking = bool(row.get("enable_thinking", False))
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    prompt_ids = _apply_qwen4_prompt(tokenizer, msgs, thinking=thinking)

    if thinking and row.get("thought"):
        tc_id = _get_think_close_id(tokenizer)
        thought_ids = tokenizer.encode(str(row["thought"]).strip(), add_special_tokens=False)
        content_ids = tokenizer.encode(str(row["assistant"]).strip(), add_special_tokens=False)
        if tc_id is not None:
            ans_ids = thought_ids + [tc_id] + content_ids + [tokenizer.eos_token_id]
        else:
            ans_ids = (
                tokenizer.encode(f"{str(row['thought']).strip()}</think>{str(row['assistant']).strip()}", add_special_tokens=False)
                + [tokenizer.eos_token_id]
            )
    else:
        ans_ids = tokenizer.encode(str(row["assistant"]).strip(), add_special_tokens=False) + [tokenizer.eos_token_id]
    full_ids = (prompt_ids + ans_ids)[:max_len]
    prompt_cut = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_cut + full_ids[prompt_cut:]
    return full_ids, labels
