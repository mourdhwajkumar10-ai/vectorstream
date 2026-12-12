"""Incremental SVG stream parser, sanitizer, and XML validator."""

from __future__ import annotations

import re
from xml.etree import ElementTree

GRAPHIC_TAGS: frozenset[str] = frozenset(
    {
        "path",
        "rect",
        "circle",
        "ellipse",
        "line",
        "polyline",
        "polygon",
        "text",
        "image",
        "use",
    }
)

TAG_RE = re.compile(
    r"<(/?)([a-zA-Z][\w:.-]*)(?:[^\"'>]|\"[^\"]*\"|'[^']*')*>",
    re.DOTALL,
)
LAYER_RE = re.compile(r'<g\b[^>]*\bid=["\']([^"\']+)["\']')
SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.DOTALL | re.IGNORECASE)
ID_ATTR_RE = re.compile(r'\bid=(["\'])([^"\']+)\1')
URL_REF_RE = re.compile(r'url\(#([^)\s"\']+)\)')
HREF_REF_RE = re.compile(r'(\b(?:xlink:)?href=)(["\'])#([^"\']+)\2')

_SCRIPT_BLOCK_RE = re.compile(r"<script\b.*?(?:</script>|$)", re.IGNORECASE | re.DOTALL)
_FOREIGN_BLOCK_RE = re.compile(
    r"<foreignObject\b.*?(?:</foreignObject>|$)", re.IGNORECASE | re.DOTALL
)
_SELF_CLOSING_SCRIPT_RE = re.compile(r"<script\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_SELF_CLOSING_FOREIGN_RE = re.compile(r"<foreignObject\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_EVENT_HANDLER_RE = re.compile(
    r"""\s+on[a-zA-Z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE,
)
_JS_URI_RE = re.compile(
    r"""(\b(?:xlink:)?href\s*=\s*)(["'])\s*javascript:[^"']*\2""",
    re.IGNORECASE,
)


def _attr_num_re(name: str) -> re.Pattern[str]:
    return re.compile(rf'\b{re.escape(name)}\s*=\s*["\']\s*([0-9]+(?:\.[0-9]+)?)')


def sanitize_svg_fragment(markup: str) -> str:
    """Strip executable scripts, foreignObject blocks, event handlers, and javascript: URIs."""
    cleaned = _SELF_CLOSING_SCRIPT_RE.sub("", markup)
    cleaned = _SCRIPT_BLOCK_RE.sub("", cleaned)
    cleaned = _SELF_CLOSING_FOREIGN_RE.sub("", cleaned)
    cleaned = _FOREIGN_BLOCK_RE.sub("", cleaned)
    cleaned = _EVENT_HANDLER_RE.sub("", cleaned)
    cleaned = _JS_URI_RE.sub(r'\1\2#\2', cleaned)
    return cleaned


def normalize_svg_open_tag(open_tag: str) -> str:
    """Ensure the root <svg> tag has viewBox and scales cleanly inside preview containers."""
    tag = open_tag
    if not re.search(r"\bviewBox\s*=", tag, re.IGNORECASE):
        wm = _attr_num_re("width").search(tag)
        hm = _attr_num_re("height").search(tag)
        w = wm.group(1) if wm else "1024"
        h = hm.group(1) if hm else "1024"
        tag = tag[:-1] + f' viewBox="0 0 {w} {h}">'
    if not re.search(r"\bpreserveAspectRatio\s*=", tag, re.IGNORECASE):
        tag = tag[:-1] + ' preserveAspectRatio="xMidYMid meet">'
    return tag


def scope_svg_ids(svg_markup: str, prefix: str) -> str:
    """Namespace SVG element IDs so multiple inline SVGs never collide in the DOM."""
    if not prefix:
        return svg_markup
    out = ID_ATTR_RE.sub(lambda m: f"id={m.group(1)}{prefix}{m.group(2)}{m.group(1)}", svg_markup)
    out = URL_REF_RE.sub(lambda m: f"url(#{prefix}{m.group(1)})", out)
    out = HREF_REF_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}#{prefix}{m.group(3)}{m.group(2)}", out
    )
    return out


def build_live_svg(raw_text: str, scope_prefix: str = "") -> tuple[str | None, int, str, bool]:
    """
    Build a renderable, sanitized SVG from partial or complete streamed model output.

    Returns (svg_markup_or_none, element_count, current_layer_name, is_complete_svg).
    """
    m_open = SVG_OPEN_RE.search(raw_text)
    if not m_open:
        return None, 0, "", False

    open_tag = sanitize_svg_fragment(normalize_svg_open_tag(m_open.group(0)))
    rest = raw_text[m_open.end() :]
    rest = sanitize_svg_fragment(rest)

    end_idx = rest.lower().find("</svg>")
    is_complete = end_idx != -1
    body = rest[:end_idx] if is_complete else rest

    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    unclosed_comment = body.rfind("<!--")
    if unclosed_comment != -1:
        body = body[:unclosed_comment]

    if not is_complete:
        last_gt = body.rfind(">")
        body = body[: last_gt + 1] if last_gt != -1 else ""

    stack: list[tuple[str, int]] = []
    elem_count = 0
    for tm in TAG_RE.finditer(body):
        is_close, name = tm.group(1), tm.group(2)
        is_self = tm.group(0).endswith("/>")
        lname = name.lower()
        if is_close:
            for i in range(len(stack) - 1, -1, -1):
                if stack[i][0].lower() == lname:
                    del stack[i:]
                    break
        elif is_self:
            if lname in GRAPHIC_TAGS:
                elem_count += 1
        else:
            if lname in GRAPHIC_TAGS:
                elem_count += 1
            stack.append((name, tm.start()))

    for i, (tag_name, start_pos) in enumerate(stack):
        if tag_name.lower() == "style":
            body = body[:start_pos]
            stack = stack[:i]
            break

    layers = LAYER_RE.findall(body)
    current_layer = layers[-1] if layers else ""

    closing = "".join(f"</{tag_name}>" for tag_name, _ in reversed(stack))
    svg_markup = f"{open_tag}{body}{closing}</svg>"
    if scope_prefix:
        svg_markup = scope_svg_ids(svg_markup, scope_prefix)
    return svg_markup, elem_count, current_layer, is_complete


def extract_clean_final_svg(raw_text: str) -> tuple[str | None, bool]:
    """Extract the final <svg>...</svg> document and validate XML well-formedness."""
    match = re.search(r"<svg\b.*?</svg>", raw_text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None, False
    svg = sanitize_svg_fragment(match.group(0))
    try:
        ElementTree.fromstring(svg)
        return svg, True
    except ElementTree.ParseError:
        return svg, False
