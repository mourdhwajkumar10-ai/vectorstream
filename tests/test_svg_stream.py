"""Unit tests for incremental SVG parsing, repair, ID scoping, and allowlist sanitization."""

from __future__ import annotations

import unittest
from pathlib import Path
from xml.etree import ElementTree

from vectorstream.svg_stream import SvgStream, build_live_svg, extract_clean_final_svg

SHOWCASE = Path(__file__).parents[1] / "examples" / "showcase"
VB = 'viewBox="0 0 10 10"'


def render(markup: str, prefix: str = "") -> str:
    svg = build_live_svg(markup, scope_prefix=prefix)[0]
    assert svg is not None
    ElementTree.fromstring(svg)  # every rendered document must be well-formed
    return svg


class StreamingTests(unittest.TestCase):
    def test_partial_stream_autocloses_tags_and_counts_elements(self) -> None:
        partial = (
            'SVG:\n<svg width="800" height="600">'
            '<g id="walls"><path d="M0 0 L10 10"/><rect x="5" y="5" width="10" height="10"'
        )
        svg, elem_count, layer, is_complete = build_live_svg(partial)
        self.assertFalse(is_complete)
        self.assertEqual(elem_count, 1)
        self.assertEqual(layer, "walls")
        assert svg is not None
        self.assertTrue(svg.endswith("</g></svg>"))
        self.assertIn('viewBox="0 0 800 600"', svg)
        self.assertIn('preserveAspectRatio="xMidYMid meet"', svg)
        ElementTree.fromstring(svg)

    def test_no_svg_yet(self) -> None:
        self.assertEqual(build_live_svg("SVG:\n<sv"), (None, 0, "", False))

    def test_trims_unclosed_comment_and_unclosed_style(self) -> None:
        svg = render(f'<svg {VB}><circle r="1"/><style>.a {{ fill: red; <!-- dangling')
        self.assertIn("<circle", svg)
        self.assertNotIn("<style>", svg)

    def test_feeding_in_pieces_matches_feeding_at_once(self) -> None:
        for path in sorted(SHOWCASE.glob("*.svg")):
            text = path.read_text(encoding="utf-8")
            stream = SvgStream("p_")
            for i in range(0, len(text), 97):
                stream.feed(text[i : i + 97])
                partial = stream.render()
                if partial is not None:
                    ElementTree.fromstring(partial)
            self.assertEqual(stream.render(), render(text, "p_"), path.name)
            self.assertTrue(stream.is_complete)

    def test_showcase_elements_and_attributes_survive_sanitizing(self) -> None:
        def shape(root: ElementTree.Element) -> list:
            return [(e.tag, dict(e.attrib), (e.text or "").strip()) for e in root.iter()]

        for path in sorted(SHOWCASE.glob("*.svg")):
            text = path.read_text(encoding="utf-8")
            clean, is_valid = extract_clean_final_svg(text)
            self.assertTrue(is_valid)
            assert clean is not None
            got = shape(ElementTree.fromstring(clean))
            got[0][1].pop("preserveAspectRatio")
            self.assertEqual(got, shape(ElementTree.fromstring(text)), path.name)


class FinalDocumentTests(unittest.TestCase):
    def test_malformed_output_is_flagged_and_actually_repaired(self) -> None:
        svg, is_valid = extract_clean_final_svg(f'<svg {VB}><g><rect width="5" height="5"/></svg>')
        self.assertFalse(is_valid)
        assert svg is not None
        root = ElementTree.fromstring(svg)
        self.assertEqual([e.tag.split("}")[1] for e in root.iter()], ["svg", "g", "rect"])

    def test_truncated_output_is_repaired(self) -> None:
        svg, is_valid = extract_clean_final_svg(f'<svg {VB}><g><rect width="5"/><path d="M0')
        self.assertFalse(is_valid)
        assert svg is not None
        ElementTree.fromstring(svg)

    def test_nested_svg_is_not_cut_at_the_inner_close_tag(self) -> None:
        svg, is_valid = extract_clean_final_svg(
            f'<svg {VB}><svg x="1"><rect/></svg><circle r="1"/></svg> trailing prose'
        )
        self.assertTrue(is_valid)
        self.assertIn("<circle", svg or "")

    def test_bare_ampersand_and_duplicate_attributes_are_repaired(self) -> None:
        svg = render(f'<svg {VB}><text x="1" x="2">A & B &lt; C</text></svg>')
        text = ElementTree.fromstring(svg)[0]
        self.assertEqual((text.text, text.get("x")), ("A & B < C", "1"))

    def test_saved_file_gets_the_namespaces_viewers_need(self) -> None:
        svg = render(f'<svg {VB}><use xlink:href="#a"/></svg>')
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', svg)
        self.assertIn('xmlns:xlink="http://www.w3.org/1999/xlink"', svg)

    def test_malformed_declaration_is_skipped(self) -> None:
        for bad in ("<![ x]>", "<![foo[x]]>"):
            markup = f"<svg {VB}><rect/>{bad}<circle/></svg>"
            stream = SvgStream()
            for char in markup:
                stream.feed(char)
            with self.subTest(bad=bad):
                self.assertIn("<rect/><circle/></svg>", render(markup))
                self.assertEqual(stream.render(), render(markup))

    def test_cdata_text_is_kept(self) -> None:
        svg = render(f"<svg {VB}><text><![CDATA[R&D <1>]]></text></svg>")
        self.assertEqual(ElementTree.fromstring(svg)[0].text, "R&D <1>")

    def test_style_cannot_produce_a_cdata_terminator(self) -> None:
        render(f"<svg {VB}><style>.a{{fill:red}}]]/**/></style></svg>")
        render(f"<svg {VB}><style>.a{{fill:red}}]]]]>></style></svg>")

    def test_no_svg(self) -> None:
        self.assertEqual(extract_clean_final_svg("I cannot draw that"), (None, False))


class ScopingTests(unittest.TestCase):
    def test_ids_and_references_are_namespaced(self) -> None:
        svg = render(
            f'<svg {VB}><defs><linearGradient id="bg"/></defs><rect fill="url(#bg)"/>'
            "<rect style=\"fill:url('#bg')\"/>"
            '<use href="#bg" xlink:href="#bg"/></svg>',
            "b1_",
        )
        self.assertIn('id="b1_bg"', svg)
        self.assertIn('fill="url(#b1_bg)"', svg)
        self.assertIn("url('#b1_bg')", svg)
        self.assertIn(' href="#b1_bg"', svg)
        self.assertIn('xlink:href="#b1_bg"', svg)

    def test_stylesheet_is_confined_to_its_own_card(self) -> None:
        css = "#a{fill:#fff} .b{fill:url(#g)}"
        svg = render(f'<svg {VB}><style>{css}</style><rect id="a" class="b"/></svg>', "p_")
        self.assertIn('data-scope="p_"', svg)
        self.assertIn('@scope ([data-scope="p_"]){#p_a{fill:#fff} .b{fill:url(#p_g)}}', svg)
        self.assertIn(f"<style>{css}</style>", render(f"<svg {VB}><style>{css}</style></svg>"))

    def test_root_rules_and_global_at_rules_work_when_scoped(self) -> None:
        keyframes = "@keyframes k{from{opacity:0}to{opacity:1}}"
        font = '@font-face{font-family:"F"}'
        css = f":root{{--c:red}}{keyframes}{font}svg{{fill:var(--c)}}"
        svg = render(f"<svg {VB}><style>{css}</style></svg>", "p_")
        self.assertIn(
            f'<style>{keyframes}{font}@scope ([data-scope="p_"])'
            "{:scope{--c:red}  :is(svg,:where(:scope)){fill:var(--c)}}</style>",
            svg,
        )

    def test_stylesheet_that_escapes_its_scope_is_dropped(self) -> None:
        leak = "body{display:none}"
        for css in (
            "}body{display:none",
            '.a{content:"{"}}body{display:none}',
            ".a{/*{*/}}b{",
            ".a{c:\"\r}}" + leak + '.b{c:"}',
            "//**/*{*/}" + leak,
            "/\x01*{*/}" + leak + "}",
            "/<![CDATA[*{*/}" + leak,
        ):
            with self.subTest(css=css):
                self.assertNotIn("<style", render(f"<svg {VB}><style>{css}</style></svg>", "p_"))


    def test_url_cannot_hide_braces_or_quotes(self) -> None:
        for url in ("url(#{)", "url(#a')", "url(#a"):
            css = f".a{{fill:{url}}}}}body{{display:none}}.b{{c:'}}"
            with self.subTest(css=css):
                svg = render(f"<svg {VB}><style>{css}</style></svg>", "p_")
                self.assertNotIn("display:none", svg)


class SanitizerTests(unittest.TestCase):
    def test_active_content_is_removed(self) -> None:
        cases = [
            f'<svg {VB} onload="alert(1)"></svg>',
            "<svg/onload=alert(1)></svg>",
            '<svg><rect width="5"/onclick=alert(1)></svg>',
            '<svg><rect width="5"\nonclick\n=\n"alert(1)"/></svg>',
            "<svg><script>alert(1)</script></svg>",
            "<svg><script>alert(1)",
            "<svg><scr<script/>ipt>alert(1)</script></svg>",
            '<svg><script href="https://evil.example/alert.js"/></svg>',
            "<svg><foreignObject><img src=x onerror=alert(1)></foreignObject></svg>",
            '<svg><iframe srcdoc="&lt;script&gt;alert(1)&lt;/script&gt;"></iframe></svg>',
            '<svg><a href="javascript:alert(1)"><rect/></a></svg>',
            '<svg><a href="java&#115;cript:alert(1)"><rect/></a></svg>',
            "<svg><a href=javascript:alert(1)><rect/></a></svg>",
            '<svg><a xlink:href="javascript:alert(1)"><rect/></a></svg>',
            '<svg><set attributeName="onclick" to="alert(1)"/></svg>',
            '<svg><animate attributeName="href" values="javascript:alert(1)"/></svg>',
            "<svg><style><img src=x onerror=alert(1)></style></svg>",
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                for svg in (render(raw), render(raw, "p_")):
                    root = ElementTree.fromstring(svg)
                    for el in root.iter():
                        self.assertNotIn(
                            el.tag.split("}")[-1],
                            {"script", "foreignObject", "iframe", "img", "a", "set", "animate"},
                        )
                        for name, value in el.attrib.items():
                            self.assertFalse(name.lower().startswith("on"), name)
                            self.assertNotIn("javascript", value.lower())

    def test_external_resources_are_removed(self) -> None:
        cases = [
            '<image href="https://evil.example/x.png"/>',
            '<image href="data:image/svg+xml;base64,AAAA"/>',
            '<use href="https://evil.example/x.svg#a"/>',
            '<rect fill="url(https://evil.example/x)"/>',
            '<rect style="fill:url(https://evil.example/x)"/>',
            r'<rect style="fill:\75rl(https://evil.example/x)"/>',
            """<rect style='a:"/*";fill:url(https://evil.example/x);b:"*/"'/>""",
            '<rect style="fill:u\x01rl(https://evil.example/x)"/>',
            "<style>.a{fill:u\x01rl(https://evil.example/x)}</style>",
            "<style>.a{fill:ur@font-face{}l(https://evil.example/x)}</style>",
            '<style>@import "https://evil.example/x.css";</style>',
            "<style>.a{fill:url(https://evil.example/x)}</style>",
            '<style>.a{background:image-set("https://evil.example/x" 1x)}</style>',
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                for prefix in ("", "p_"):
                    svg = render(f"<svg {VB}>{raw}</svg>", prefix)
                    self.assertNotIn("url(https", svg)
                    self.assertNotIn("svg+xml", svg)
                    if "@font-face" not in raw:  # there the address survives, but not as a URL
                        self.assertNotIn("evil.example", svg)

    def test_only_the_unsafe_part_of_a_stylesheet_is_removed(self) -> None:
        font = "https://evil.example/css2?family=Inter:wght@400;700"
        for css in (
            f'@import url("{font}");.a{{fill:red}}',
            f"@import url({font});.a{{fill:red}}",
            f"@import '{font}';.a{{fill:red}}",
            f".a{{background:url({font});fill:red}}",
        ):
            with self.subTest(css=css):
                svg = render(f"<svg {VB}><style>{css}</style></svg>")
                self.assertIn("<style>.a{fill:red}</style>", svg)

    def test_embedded_raster_and_link_children_survive(self) -> None:
        svg = render(
            f'<svg {VB}><image href="data:image/png;base64,AAAA"/>'
            '<a href="https://example.com"><rect width="1"/></a></svg>'
        )
        self.assertIn("data:image/png;base64,AAAA", svg)
        self.assertIn('<rect width="1"', svg)


if __name__ == "__main__":
    unittest.main()
