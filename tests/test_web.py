import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"


class TestWebDemo(unittest.TestCase):
    def test_files_exist(self):
        for path in (ROOT / "index.html", WEB / "index.html",
                     WEB / "weather.js", WEB / "style.css"):
            self.assertTrue(path.is_file(), f"missing {path}")

    def test_no_external_resources(self):
        pattern = re.compile(r"https?://|//cdn\.|url\(\s*['\"]?https?:", re.I)
        for path in (ROOT / "index.html", WEB / "index.html",
                     WEB / "weather.js", WEB / "style.css"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(pattern.search(text),
                              f"external resource reference in {path}")
            # no external src/href attributes either
            for attr in re.findall(r'(?:src|href)\s*=\s*"([^"]+)"', text):
                self.assertFalse(attr.startswith(("http:", "https:", "//")),
                                 f"external {attr} in {path}")

    def test_simulation_label_present(self):
        html = (WEB / "index.html").read_text(encoding="utf-8").lower()
        self.assertIn("simulation", html)
        self.assertIn("synthetic", html)
        js = (WEB / "weather.js").read_text(encoding="utf-8").lower()
        self.assertIn("synthetic", js)

    def test_root_redirect_present(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("web/", html)
        self.assertTrue('http-equiv="refresh"' in html
                        or "location.replace" in html)

    def test_demo_features_present(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        for marker in ('id="map"', 'id="loading"', 'id="play"',
                       'id="step"', 'id="speed"', 'id="chart"'):
            self.assertIn(marker, html)
        js = (WEB / "weather.js").read_text(encoding="utf-8")
        for marker in ("createRadialGradient", "prefers-reduced-motion",
                       "keydown", "envelope", "Math.exp"):
            self.assertIn(marker, js)


if __name__ == "__main__":
    unittest.main()
