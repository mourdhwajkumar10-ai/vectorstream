"""Unit tests for incremental SVG stream parsing, ID scoping, and XSS sanitization."""

from __future__ import annotations

import unittest
from xml.etree import ElementTree

from vectorstream.svg_stream import (
    build_live_svg,
    extract_clean_final_svg,
    normalize_svg_open_tag,
    sanitize_svg_fragment,
    scope_svg_ids,
)


class SvgStreamTests(unittest.TestCase):
    def test_partial_stream_autocloses_tags_and_counts_elements(self) -> None:
        partial = (
            'SVG:\n<svg width="800" height="600">'
            '<g id="walls"><path d="M0 0 L10 10"/><rect x="5" y="5" width="10" height="10"'
        )
        svg, elem_count, layer, is_complete = build_live_svg(partial)
        self.assertIsNotNone(svg)
        self.assertFalse(is_complete)
        self.assertEqual(elem_count, 1)
        self.assertEqual(layer, "walls")
        assert svg is not None
        self.assertTrue(svg.endswith("</g></svg>"))
        self.assertIn('viewBox="0 0 800 600"', svg)
        ElementTree.fromstring(svg)

    def test_trims_unclosed_comment_and_unclosed_style(self) -> None:
        partial = (
            '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="10"/>'
            '<style>.a { fill: red; <!-- dangling'
        )
        svg, elem_count, _, is_complete = build_live_svg(partial)
        self.assertIsNotNone(svg)
        self.assertFalse(is_complete)
        self.assertEqual(elem_count, 1)
        assert svg is not None
        self.assertNotIn("<style>", svg)
        ElementTree.fromstring(svg)

    def test_scope_svg_ids_namespaces_defs_and_references(self) -> None:
        markup = (
            '<svg viewBox="0 0 10 10"><defs><linearGradient id="bg"/></defs>'
            '<rect fill="url(#bg)"/><use href="#bg" xlink:href="#bg"/></svg>'
        )
        scoped = scope_svg_ids(markup, "b1_s0_")
        self.assertIn('id="b1_s0_bg"', scoped)
        self.assertIn("url(#b1_s0_bg)", scoped)
        self.assertIn('href="#b1_s0_bg"', scoped)
        self.assertIn('xlink:href="#b1_s0_bg"', scoped)

    def test_sanitize_strips_scripts_foreign_object_and_handlers(self) -> None:
        unsafe = (
            '<svg viewBox="0 0 10 10" onload="alert(1)">'
            "<script>alert(2)</script>"
            "<foreignObject><div>xss</div></foreignObject>"
            '<a href="javascript:alert(3)"><rect onclick="evil()" width="5" height="5"/></a>'
            "</svg>"
        )
        cleaned = sanitize_svg_fragment(unsafe)
        self.assertNotIn("<script", cleaned.lower())
        self.assertNotIn("<foreignobject", cleaned.lower())
        self.assertNotIn("onload=", cleaned.lower())
        self.assertNotIn("onclick=", cleaned.lower())
        self.assertNotIn("javascript:", cleaned.lower())

        svg, is_valid = extract_clean_final_svg(unsafe)
        self.assertTrue(is_valid)
        self.assertIsNotNone(svg)

    def test_extract_clean_final_svg_detects_malformed_xml(self) -> None:
        raw = '<svg viewBox="0 0 10 10"><g><rect width="5" height="5"/></svg>'
        svg, is_valid = extract_clean_final_svg(raw)
        self.assertIsNotNone(svg)
        self.assertFalse(is_valid)

    def test_normalize_svg_open_tag_adds_defaults(self) -> None:
        normalized = normalize_svg_open_tag('<svg width="512" height="256">')
        self.assertIn('viewBox="0 0 512 256"', normalized)
        self.assertIn('preserveAspectRatio="xMidYMid meet"', normalized)


if __name__ == "__main__":
    unittest.main()
