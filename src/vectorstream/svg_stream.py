"""Incremental SVG stream parser that rebuilds model output from an allowlist.

Nothing from the model is passed through verbatim. Markup is tokenized, and only known-safe
elements and attributes are re-serialized, so the result is always well-formed XML and
anything unrecognized is dropped rather than having to be anticipated.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from xml.etree import ElementTree

GRAPHIC_TAGS: frozenset[str] = frozenset(
    "path rect circle ellipse line polyline polygon text image use".split()
)

_TEXT_TAGS = frozenset("text tspan textPath title desc".split())

# HTMLParser lowercases names, so these map back to SVG's case-sensitive spelling.
# Deliberately absent: script, foreignObject, a, and the animation elements, which can
# rewrite attributes after sanitizing.
_ELEMENTS: dict[str, str] = {
    name.lower(): name
    for name in (
        "svg g defs symbol title desc path rect circle ellipse line polyline polygon text tspan "
        "textPath image use linearGradient radialGradient stop pattern clipPath mask marker filter "
        "feBlend feColorMatrix feComponentTransfer feComposite feConvolveMatrix feDiffuseLighting "
        "feDisplacementMap feDistantLight feDropShadow feFlood feFuncA feFuncB feFuncG feFuncR "
        "feGaussianBlur feMerge feMergeNode feMorphology feOffset fePointLight feSpecularLighting "
        "feSpotLight feTile feTurbulence"
    ).split()
}

_ATTRIBUTES: dict[str, str] = {
    name.lower(): name
    for name in (
        # Structure and geometry
        "id class style transform transform-origin viewBox preserveAspectRatio version width "
        "height x y x1 y1 x2 y2 cx cy r rx ry fx fy fr d points pathLength dx dy rotate "
        "textLength lengthAdjust startOffset method spacing side role aria-label xml:space "
        # Paint servers, clipping, markers
        "gradientUnits gradientTransform spreadMethod offset patternUnits patternContentUnits "
        "patternTransform clipPathUnits maskUnits maskContentUnits markerUnits markerWidth "
        "markerHeight refX refY orient "
        # Presentation
        "alignment-baseline baseline-shift clip clip-path clip-rule color color-interpolation "
        "color-interpolation-filters direction display dominant-baseline fill fill-opacity "
        "fill-rule filter flood-color flood-opacity font font-family font-size font-size-adjust "
        "font-stretch font-style font-variant font-weight image-rendering letter-spacing "
        "lighting-color marker marker-end marker-mid marker-start mask mask-type mix-blend-mode "
        "opacity overflow paint-order shape-rendering stop-color stop-opacity stroke "
        "stroke-dasharray stroke-dashoffset stroke-linecap stroke-linejoin stroke-miterlimit "
        "stroke-opacity stroke-width text-anchor text-decoration text-rendering unicode-bidi "
        "vector-effect visibility white-space word-spacing writing-mode "
        # Filter primitives
        "filterUnits primitiveUnits in in2 result mode type values tableValues slope intercept "
        "amplitude exponent operator k1 k2 k3 k4 order kernelMatrix divisor bias targetX targetY "
        "edgeMode preserveAlpha surfaceScale diffuseConstant specularConstant specularExponent "
        "scale xChannelSelector yChannelSelector azimuth elevation pointsAtX pointsAtY pointsAtZ "
        "limitingConeAngle z stdDeviation radius baseFrequency numOctaves seed stitchTiles"
    ).split()
}

_DATA_ATTR_RE = re.compile(r"data-[a-z0-9_.-]+")
_RASTER_URI_RE = re.compile(r"data:image/(?:png|jpeg|gif|webp);base64,[a-z0-9+/=\s]*", re.IGNORECASE)
_XML_ILLEGAL_RE = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_NUMBER_RE = re.compile(r"\s*(\d+(?:\.\d+)?)(?:px)?\s*")

# Backslashes are refused outright because CSS escapes can spell any of the other tokens.
# Only simple url(#id) references pass: browsers read quotes and braces inside url() differently
# from elsewhere, which would defeat the check that braces are balanced.
_UNSAFE_CSS_RE = re.compile(
    r"""\\|@import|image-set\(|src\(|expression\("""
    r"""|url\((?!\s*(?:"\s*\#[^"\n]*"|'\s*\#[^'\n]*'|\#[^\s"'(){};]*)\s*\))""",
    re.IGNORECASE,
)
_URL_REF_RE = re.compile(r"""(url\(\s*["']?\s*#)""", re.IGNORECASE)
_CSS_ID_SELECTOR_RE = re.compile(r"#(?=[\w-]+[^{}]*\{)")
_CSS_COMMENT_RE = re.compile(r"/\*.*?(?:\*/|$)", re.DOTALL)
_CSS_STRING_RE = re.compile(r""""[^"\n]*"|'[^'\n]*'""")
# One declaration, selector, or at-rule prelude. Semicolons in strings and url() don't end it.
_CSS_STATEMENT_RE = re.compile(
    r"""(?:"[^"\n]*"|'[^'\n]*'|url\((?:"[^"]*"|'[^']*'|[^"'()])*\)|[^;{}"'])+;?""", re.IGNORECASE
)
_CSS_ROOT_RE = re.compile(r":root(?![\w-])", re.IGNORECASE)
_CSS_SVG_SELECTOR_RE = re.compile(r"""(?<![\w.#:="'-])svg(?![\w-])(?=[^{};]*\{)""", re.IGNORECASE)
_CSS_BODY = r"""(?:[^{}"']|"[^"\n]*"|'[^'\n]*')*"""
_CSS_GLOBAL_RULE_RE = re.compile(
    rf"@(?:-webkit-)?keyframes\s[^{{}}\"']*\{{(?:[^{{}}\"']*\{{{_CSS_BODY}\}})*\s*\}}"
    rf"|@font-face\s*\{{{_CSS_BODY}\}}",
    re.IGNORECASE,
)


def _escape(text: str) -> str:
    text = _XML_ILLEGAL_RE.sub("", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _css_blocks_are_balanced(css: str) -> bool:
    if "/*" in css:  # comments are already stripped, so removing something created this one
        return False
    depth = 0
    for char in _CSS_STRING_RE.sub("", css):
        depth += (char == "{") - (char == "}")
        if depth < 0:
            return False
    return depth == 0


class SvgStream(HTMLParser):
    """Consumes model output as it arrives; `render()` gives a valid document at any point.

    With a `scope_prefix`, IDs, references, and stylesheets are confined to this document so
    that several SVGs can be inlined in one page.
    """

    def __init__(self, scope_prefix: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.elem_count = 0
        self.layer = ""
        self.is_complete = False
        self._prefix = scope_prefix
        self._out: list[str] = []
        self._stack: list[str] = []
        self._raw_tag: str | None = None  # inside <script> or <style>
        self._css: list[str] = []

    def feed(self, data: str) -> None:
        # Newer Pythons hold text back until more arrives, which would hide the last shapes.
        self._parse_threshold = 1
        # Removed before any checks, so they can't hide a token that appears once they're gone.
        super().feed(_XML_ILLEGAL_RE.sub("", data))

    def render(self) -> str | None:
        if not self._out:
            return None
        return "".join(self._out) + "".join(f"</{name}>" for name in reversed(self._stack))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._open(tag, attrs, self_closing=False) and tag in ("script", "style"):
            self._raw_tag = tag
            self._css = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._open(tag, attrs, self_closing=True)

    def handle_endtag(self, tag: str) -> None:
        if self._raw_tag:
            if tag == self._raw_tag:
                if tag == "style":
                    self._emit_style("".join(self._css))
                self._raw_tag = None
            return
        name = _ELEMENTS.get(tag)
        if name not in self._stack:
            return
        while True:
            closed = self._stack.pop()
            self._out.append(f"</{closed}>")
            if closed == name:
                break
        self.is_complete = not self._stack

    def parse_html_declaration(self, i: int) -> int:
        try:
            return super().parse_html_declaration(i)
        except AssertionError:  # malformed `<![`, which the model can produce; skip the tag
            return self.rawdata.find(">", i) + 1 or -1

    def unknown_decl(self, data: str) -> None:
        if data.startswith("CDATA["):
            self.handle_data(data.removeprefix("CDATA["))

    def handle_data(self, data: str) -> None:
        if self._raw_tag:
            self._css.append(data)
        elif self._stack and self._stack[-1] in _TEXT_TAGS:
            self._out.append(_escape(data))

    def _open(self, tag: str, attrs: list[tuple[str, str | None]], self_closing: bool) -> bool:
        """Emit an element if allowed. Returns whether we are inside a live document."""
        if self.is_complete or not (self._stack or tag == "svg"):
            return False
        name = _ELEMENTS.get(tag)
        if name is None:
            return True

        is_root = not self._stack
        safe = self._safe_attributes(name, attrs)
        if is_root:
            safe = self._root_attributes(safe)
        self._out.append(
            f"<{name}"
            + "".join(f' {k}="{_escape(v).replace(chr(34), "&quot;")}"' for k, v in safe.items())
            + ("/>" if self_closing else ">")
        )
        if not self_closing:
            self._stack.append(name)
        elif is_root:
            self.is_complete = True

        if name in GRAPHIC_TAGS:
            self.elem_count += 1
        elif name == "g":
            self.layer = dict(attrs).get("id") or self.layer
        return True

    def _safe_attributes(self, element: str, attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        safe: dict[str, str] = {}
        for raw_name, raw_value in attrs:
            value = raw_value or ""
            if raw_name in ("href", "xlink:href"):
                name = raw_name
                if value.startswith("#"):
                    value = f"#{self._prefix}{value[1:]}"
                elif not (element == "image" and _RASTER_URI_RE.fullmatch(value)):
                    continue
            else:
                name = _ATTRIBUTES.get(raw_name) or (
                    raw_name if _DATA_ATTR_RE.fullmatch(raw_name) else ""
                )
                if not name or _UNSAFE_CSS_RE.search(value):
                    continue
                if name == "id":
                    value = self._prefix + value
                else:
                    value = self._scope_urls(value)
            safe.setdefault(name, value)
        return safe

    def _root_attributes(self, safe: dict[str, str]) -> dict[str, str]:
        if "viewBox" not in safe:
            width = _NUMBER_RE.fullmatch(safe.get("width", ""))
            height = _NUMBER_RE.fullmatch(safe.get("height", ""))
            w = width.group(1) if width else "1024"
            h = height.group(1) if height else "1024"
            safe["viewBox"] = f"0 0 {w} {h}"
        safe.setdefault("preserveAspectRatio", "xMidYMid meet")
        if self._prefix:
            safe["data-scope"] = self._prefix
        return {
            "xmlns": "http://www.w3.org/2000/svg",
            "xmlns:xlink": "http://www.w3.org/1999/xlink",
            **safe,
        }

    def _scope_urls(self, value: str) -> str:
        return _URL_REF_RE.sub(rf"\g<1>{self._prefix}", value)

    def _emit_style(self, css: str) -> None:
        css = _CSS_COMMENT_RE.sub("", css.replace("\r", "\n"))
        css = css.replace("<![CDATA[", "").replace("]]>", "")
        css = _CSS_STATEMENT_RE.sub(
            lambda m: "" if _UNSAFE_CSS_RE.search(m.group()) else m.group(), css
        )
        if _UNSAFE_CSS_RE.search(css) or not _css_blocks_are_balanced(css):
            return
        if self._prefix:
            css = _CSS_ID_SELECTOR_RE.sub(f"#{self._prefix}", self._scope_urls(css))
            # These are only valid at the top level, and don't select anything by themselves.
            global_rules = "".join(_CSS_GLOBAL_RULE_RE.findall(css))
            css = _CSS_ROOT_RE.sub(":scope", _CSS_GLOBAL_RULE_RE.sub(" ", css))
            # A bare `svg` would only match descendants of the scope; :where() adds no specificity.
            css = _CSS_SVG_SELECTOR_RE.sub(":is(svg,:where(:scope))", css)
            if not _css_blocks_are_balanced(css):
                return
            css = f'{global_rules}@scope ([data-scope="{self._prefix}"]){{{css}}}'
        # Quotes are legal in text content, so only markup characters need escaping.
        escaped = _escape(css).replace("&gt;", ">").replace("]]>", "]]&gt;")
        self._out.append(f"<style>{escaped}</style>")


def build_live_svg(raw_text: str, scope_prefix: str = "") -> tuple[str | None, int, str, bool]:
    """
    Build a renderable, sanitized SVG from partial or complete model output.

    Returns (svg_markup_or_none, element_count, current_layer_name, is_complete_svg).
    """
    stream = SvgStream(scope_prefix)
    stream.feed(raw_text)
    return stream.render(), stream.elem_count, stream.layer, stream.is_complete


def _has_well_formed_svg(raw_text: str) -> bool:
    start = raw_text.find("<svg")
    if start == -1:
        return False
    # Nested <svg> elements mean the first </svg> is not necessarily the last.
    for end in re.finditer(r"</svg\s*>", raw_text):
        try:
            ElementTree.fromstring(raw_text[start : end.end()])
            return True
        except ElementTree.ParseError:
            continue
    return False


def extract_clean_final_svg(raw_text: str) -> tuple[str | None, bool]:
    """Return the sanitized document, and whether the model's own output was well-formed.

    The returned SVG is well-formed either way; False means it had to be repaired.
    """
    svg, _, _, _ = build_live_svg(raw_text)
    return svg, svg is not None and _has_well_formed_svg(raw_text)
