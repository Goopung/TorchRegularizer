"""The documentation must be true: README code runs, shown output is what the code prints, files agree."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from _helpers import ROOT as _ROOT
from _helpers import TestCase, tr

ROOT = Path(_ROOT)
HAS_SOURCE_TREE = (ROOT / "README.md").exists() and (ROOT / "examples").is_dir()
if HAS_SOURCE_TREE and str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))


@unittest.skipUnless(HAS_SOURCE_TREE, "needs the project folder (README, docs, examples)")
class TestReadme(TestCase):
    def test_code_runs_and_prints_what_the_page_shows(self):
        """Numbers are compared to a tolerance here; ``python tools/check_readme.py`` compares them exactly."""
        import check_readme

        results = check_readme.run(ROOT / "README.md")
        self.assertGreaterEqual(len(results), 10)
        self.assertGreaterEqual(sum(1 for _, _, shown in results if shown is not None), 8)
        exact = os.environ.get("TORCHREGULARIZER_README_EXACT") == "1"
        for index, printed, shown in results:
            if shown is None:
                self.assertEqual(printed, [], f"block {index} prints, but the page shows no output")
                continue
            self.assertEqual(len(printed), len(shown), f"block {index}: {printed!r}")
            for got, want in zip(printed, shown):
                self.assertTrue(check_readme.same_line(got, want, tolerant=not exact),
                                f"block {index}:\n    shown   {want}\n    printed {got}")

    def test_the_comparison_itself(self):
        import check_readme

        self.assertTrue(check_readme.same_line("risk 0.2919", "risk 0.2919", tolerant=False))
        self.assertFalse(check_readme.same_line("risk 0.2920", "risk 0.2919", tolerant=False))
        self.assertTrue(check_readme.same_line("risk 0.2920", "risk 0.2919", tolerant=True))
        self.assertFalse(check_readme.same_line("risk 0.9", "risk 0.2919", tolerant=True))
        self.assertFalse(check_readme.same_line("loss 0.2919", "risk 0.2919", tolerant=True))
        self.assertEqual(check_readme.blocks("a\n```python\nx = 1\n```\n```text\n1\n```\n"),
                         [("python", "x = 1\n"), ("text", "1\n")])

    def test_exact_lines(self):
        """Lines of the shown output that do not depend on training are compared exactly."""
        from collections import Counter

        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(str(tr.available("graph")), text)
        card = tr.info("dropconnect")
        self.assertIn(f"{card.title} | {card.granularity} | {card.source}", text)
        families = dict(Counter(card.family for card in tr.method_table()))
        self.assertIn(f"{len(tr.method_table())} cards: {families}", text)

    def test_counts_stated_in_the_text(self):
        """The pages say how many cards, families and catalog entries there are; keep the statements true."""
        cards = len(tr.method_table())
        families = len({card.family for card in tr.method_table()})
        entries = len(tr.catalog())
        english = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
        names = {11: "eleven"}                              # the page spells this number out
        self.assertIn(f"{cards} method cards in {names.get(families, families)} families", english)
        self.assertIn(f"The {cards} methods of the library", english)
        self.assertIn(f"name of {entries} regularization methods", english)
        chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
        self.assertIn(f"共 {cards} 张方法卡片，分属 {families} 个方法族", chinese)
        self.assertIn(f"库里的 {cards} 个方法", chinese)
        self.assertIn(f"共 {entries} 个正则化方法", chinese)

    def test_names_on_the_page_exist(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for match in re.finditer(r"\btr\.([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)", text):
            target = tr
            for name in match.group(1).split("."):
                self.assertTrue(hasattr(target, name), f"README names tr.{match.group(1)}")
                target = getattr(target, name)
        holders = {"Classical": tr, "Adaptive": tr, "Structured": tr, "Transformer": tr, "Recurrent": tr.recurrent,
                   "Graph": tr.graph, "Data": tr.data, "Schedules": tr.schedulers,
                   "Penalties and constraints": tr.penalties, "Losses": tr.losses, "Optimization": tr.optim}
        table = text.split("| Family | Classes |")[1].split("\n\n")[0]
        rows = [line.split("|")[1:3] for line in table.strip().split("\n")[1:]]
        self.assertEqual([family.strip() for family, _ in rows], list(holders))
        for family, cell in rows:
            holder = holders[family.strip()]
            names = re.findall(r"`([A-Za-z_][A-Za-z0-9_.]*)`", cell)
            self.assertGreaterEqual(len(names), 4, family)
            for name in names:
                target = holder
                for part in name.split("."):
                    if target is holder and part == holder.__name__.rsplit(".", 1)[-1]:
                        continue                                        # the package prefix of the first name
                    self.assertTrue(hasattr(target, part), f"README table names {name} under {family}")
                    target = getattr(target, part)

    def test_the_two_tables_name_the_same_classes(self):
        def names(path, header):
            table = (ROOT / path).read_text(encoding="utf-8").split(header)[1].split("\n\n")[0]
            return [re.findall(r"`([A-Za-z_][A-Za-z0-9_.]*)`", line) for line in table.strip().split("\n")[1:]]

        self.assertEqual(names("README.md", "| Family | Classes |"), names("README.zh-CN.md", "| 类别 | 类 |"))

    def test_the_two_languages_show_the_same_code(self):
        from check_readme import blocks

        english = blocks((ROOT / "README.md").read_text(encoding="utf-8"))
        chinese = blocks((ROOT / "README.zh-CN.md").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len([b for b in english if b[0] == "python"]), 10)
        self.assertEqual([b for b in english if b[0] in ("python", "text")],
                         [b for b in chinese if b[0] in ("python", "text")])

    def test_the_two_languages_show_the_same_figures(self):
        def figures(name):
            return re.findall(r'<img src="([^"]+)"', (ROOT / name).read_text(encoding="utf-8"))

        english = figures("README.md")
        self.assertEqual(english, figures("README.zh-CN.md"))
        self.assertEqual(len(english), len(set(english)))
        drawn = sorted(f"docs/figures/{path.name}" for path in (ROOT / "docs" / "figures").iterdir())
        self.assertEqual(sorted(english), drawn)             # every figure is on the page, and nothing else


@unittest.skipUnless(HAS_SOURCE_TREE, "needs the project folder (README, docs, examples)")
class TestGeneratedDocs(TestCase):
    def test_method_cards_and_catalog_are_up_to_date(self):
        import make_docs

        for relative, build in make_docs.FILES.items():
            path = ROOT / relative
            self.assertTrue(path.exists(), relative)
            self.assertEqual(path.read_text(encoding="utf-8"), build(),
                             f"{relative} is out of date; run python tools/make_docs.py")

    def test_versions_agree(self):
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(f'version = "{tr.__version__}"', project)
        self.assertIn(f"version: {tr.__version__}", (ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        self.assertIn(f"## {tr.__version__}", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))

    def test_links_point_to_files(self):
        for name in ("README.md", "README.zh-CN.md", "docs/ANALYSIS.md", "docs/METHODS.md", "docs/CATALOG.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            targets = re.findall(r"\]\(([^)#]+?)(?:#[^)]*)?\)", text) + re.findall(r'<img src="([^"]+)"', text)
            for target in targets:
                if "://" in target:
                    continue
                self.assertTrue(((ROOT / name).parent / target).exists(), f"{name} links to {target}")

    def test_the_figure_script_places_every_family(self):
        """The picture of the families is drawn from the registry; a new family needs a tile on it."""
        try:
            import make_figures
        except ImportError as error:                         # matplotlib or Pillow is not installed
            self.skipTest(f"the figure script cannot be imported: {error}")
        placed = [family for _, _, families in make_figures.FAMILY_GROUPS for family in families]
        self.assertEqual(sorted(placed), sorted(tr.core.FAMILY_ORDER))
        self.assertEqual(set(make_figures.FAMILY_NAMES), set(tr.core.FAMILY_ORDER))
        self.assertEqual(set(make_figures.FAMILY_TILES), set(tr.core.FAMILY_ORDER))
        written = {f"{name}" for name in ("mask_gallery.gif", "decision_boundaries.png", "schedules.png",
                                          "families.png", "keep_maps.png")}
        self.assertEqual({path.name for path in (ROOT / "docs" / "figures").iterdir()}, written)
        self.assertEqual(len(make_figures.FIGURES), len(written))
        self.assertTrue(make_figures.PICTURE.is_file())      # the photograph of the gallery ships with the script


@unittest.skipUnless(HAS_SOURCE_TREE, "needs the project folder (README, docs, examples)")
class TestExamples(TestCase):
    def test_examples_run(self):
        """Every example runs in a process of its own (one of them registers a method), warnings as errors."""
        scripts = sorted(p for p in (ROOT / "examples").glob("*.py") if not p.name.startswith("_"))
        self.assertGreaterEqual(len(scripts), 3)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        if os.environ.get("TORCHREGULARIZER_TEST_INSTALLED") != "1":
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        for script in scripts:
            with self.subTest(script=script.name):
                done = subprocess.run([sys.executable, "-X", "utf8", "-W", "error", str(script)],
                                      capture_output=True, text=True, encoding="utf-8", env=env, timeout=600)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                output = done.stdout
                self.assertIn("synthetic", output.splitlines()[0].lower(),
                              "an example must say in its first line that its data are synthetic")
                self.assertIsNone(re.search(r"\bnan\b", output.lower()), "an example printed nan")

    def test_the_pages_list_every_script(self):
        scripts = sorted(p.name for p in (ROOT / "examples").glob("*.py") if not p.name.startswith("_"))
        english, chinese = {6: ("six", "六")}[len(scripts)]             # the pages spell the number out
        pages = (("README.md", "| Script | Shows |", f"holds {english} scripts"),
                 ("README.zh-CN.md", "| 脚本 | 展示什么 |", f"有{chinese}个脚本"))
        for name, header, count in pages:
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn(count, text, name)
            table = text.split(header)[1].split("\n\n")[0]
            self.assertEqual(re.findall(r"^\| `([^`]+\.py)` \|", table, flags=re.M), scripts, name)


@unittest.skipUnless(HAS_SOURCE_TREE, "needs the project folder (README, docs, examples)")
class TestSources(TestCase):
    def test_files_parse_with_the_oldest_declared_grammar(self):
        """A syntax check only: the project declares Python 3.9 and has been run with 3.11."""
        import ast

        declared = re.search(r'requires-python = ">=3\.(\d+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIsNotNone(declared)
        version = (3, int(declared.group(1)))
        files = sorted(p for folder in ("src", "tests", "examples", "tools") for p in (ROOT / folder).rglob("*.py"))
        self.assertGreaterEqual(len(files), 80)
        for path in files:
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{path.name} starts with a byte-order mark")
            self.assertNotIn(b"\r\n", raw, f"{path.name} has Windows line ends")
            source = raw.decode("utf-8")
            ast.parse(source, filename=str(path), feature_version=version)
            if source.strip():
                self.assertIn("from __future__ import annotations", source, path.name)


if __name__ == "__main__":
    unittest.main()
