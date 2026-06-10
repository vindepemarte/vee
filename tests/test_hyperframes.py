from engine.render.hyperframes import _subs


def test_subs_builds_escaped_bullet_html():
    brand = {
        "name": "VEE",
        "colors": {
            "background": "#000000",
            "surface": "#111111",
            "primary": "#222222",
            "accent": "#333333",
            "text": "#ffffff",
            "muted": "#999999",
        },
        "fonts": {"heading": "Helvetica"},
    }

    subs = _subs(brand, {"bullets": "Use <safe> text\nShip it"}, 5.0)

    assert subs["{{BULLETS_HTML}}"] == (
        "<li>Use &lt;safe&gt; text</li>\n<li>Ship it</li>")
