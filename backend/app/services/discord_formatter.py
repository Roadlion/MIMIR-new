# backend/app/services/discord_formatter.py
"""
Discord Markdown Formatter & Fence-Safe Chunker
=============================================
Converts LLM / Oracle markdown into Discord-safe messages:
1. Detects GitHub-style pipe tables (unsupported natively by Discord).
   - Narrow tables (<= 55 chars wide) -> padded monospace ```text``` blocks.
   - Wide tables (> 55 chars wide)    -> mobile-friendly vertical bullet cards.
2. Splits responses > 1,900 chars into sequential chunks along paragraph/line
   boundaries while preserving open ``` code fences across chunk splits.
"""

import re
from typing import List, Optional

_SEP_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?:\s*:?-{2,}:?\s*\|?)?\s*$")
_FENCE_RE = re.compile(r"^\s*```(.*)$")


def _split_table_row(line: str) -> List[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _render_table_for_discord(table_lines: List[str], max_mono_width: int = 55) -> List[str]:
    if len(table_lines) < 2:
        return table_lines

    headers = _split_table_row(table_lines[0])
    rows = [_split_table_row(ln) for ln in table_lines[2:]]
    num_cols = max([len(headers)] + [len(r) for r in rows] + [1])

    def _pad_row(r: List[str]) -> List[str]:
        return r + [""] * (num_cols - len(r))

    headers = _pad_row(headers)
    rows = [_pad_row(r[:num_cols]) for r in rows]

    # Clean markdown emphasis inside monospace cells so alignment holds
    def _plain(val: str) -> str:
        return val.replace("**", "").replace("`", "").strip()

    plain_headers = [_plain(h) for h in headers]
    plain_rows = [[_plain(c) for c in r] for r in rows]

    col_widths = [
        max([len(plain_headers[i])] + [len(r[i]) for r in plain_rows])
        for i in range(num_cols)
    ]
    total_width = sum(col_widths) + (3 * (num_cols - 1))

    if total_width <= max_mono_width:
        fmt_header = " | ".join(plain_headers[i].ljust(col_widths[i]) for i in range(num_cols))
        fmt_sep = "-+-".join("-" * col_widths[i] for i in range(num_cols))
        out = ["```text", fmt_header, fmt_sep]
        for r in plain_rows:
            out.append(" | ".join(r[i].ljust(col_widths[i]) for i in range(num_cols)))
        out.append("```")
        return out

    # Wide table -> mobile-friendly vertical bullet cards
    out = []
    for r in rows:
        lead_label = plain_headers[0]
        lead_val = r[0].strip() or "N/A"
        kv_parts = []
        for idx in range(1, num_cols):
            val = r[idx].strip()
            if val:
                hdr = plain_headers[idx] or f"Col {idx + 1}"
                kv_parts.append(f"**{hdr}:** {val}")
        prefix = f"• **{lead_val}**" if lead_label else f"• {lead_val}"
        if kv_parts:
            out.append(f"{prefix} — " + " · ".join(kv_parts))
        else:
            out.append(prefix)
    return out


def format_for_discord(markdown_text: str, max_mono_width: int = 55) -> str:
    """Formats GFM markdown (especially pipe tables) for clean Discord mobile/desktop rendering."""
    if not markdown_text:
        return ""

    lines = markdown_text.splitlines()
    out_lines: List[str] = []
    in_fence = False
    i = 0

    while i < len(lines):
        line = lines[i]
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            out_lines.append(line)
            i += 1
            continue

        if (
            not in_fence
            and "|" in line
            and i + 1 < len(lines)
            and _SEP_ROW_RE.match(lines[i + 1])
        ):
            table_block = [line, lines[i + 1]]
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                table_block.append(lines[j])
                j += 1
            out_lines.extend(_render_table_for_discord(table_block, max_mono_width=max_mono_width))
            i = j
            continue

        out_lines.append(line)
        i += 1

    return "\n".join(out_lines).strip()


def _track_fence_state(text: str, initial_fence: Optional[str] = None) -> Optional[str]:
    """Return active fence language string (e.g. 'text' or '') if a code block remains open, else None."""
    open_fence = initial_fence
    for ln in text.splitlines():
        m = _FENCE_RE.match(ln)
        if m:
            if open_fence is None:
                open_fence = m.group(1).strip()
            else:
                open_fence = None
    return open_fence


def chunk_discord_message(text: str, max_len: int = 1900) -> List[str]:
    """
    Split text into chunks of at most `max_len` characters while breaking cleanly on
    paragraph/line boundaries and preserving open code fences across chunk boundaries.
    """
    if not text:
        return [""]
    text = text.strip()
    if len(text) <= max_len:
        return [text]

    chunks: List[str] = []
    remaining = text
    active_fence: Optional[str] = None
    fence_reserve = 4  # len("\n```")

    while remaining:
        prefix = f"```{active_fence}\n" if active_fence is not None else ""
        budget = max(50, max_len - len(prefix) - fence_reserve)

        if len(prefix) + len(remaining) <= max_len:
            chunks.append(prefix + remaining)
            break

        window = remaining[:budget]
        split_idx = -1

        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx > int(budget * 0.35):
                split_idx = idx + (0 if sep in ("\n\n", "\n") else 1)
                break
        if split_idx <= 0:
            split_idx = budget

        piece = remaining[:split_idx].rstrip()
        if not piece:
            piece = remaining[:budget]
            split_idx = len(piece)

        end_fence = _track_fence_state(piece, initial_fence=active_fence)
        chunk_body = prefix + piece
        if end_fence is not None:
            chunk_body += "\n```"

        chunks.append(chunk_body)
        active_fence = end_fence
        remaining = remaining[split_idx:].lstrip("\n")

    return chunks
