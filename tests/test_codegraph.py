"""Run with: python -m unittest"""
import os, subprocess, tempfile, unittest
from pathlib import Path
from codegraph import build, evaluate, import_edges, keyword, pagerank, ranked

class CodeGraphTest(unittest.TestCase):
    def test_zero_weight_edges_do_not_divide_by_zero(self):
        self.assertEqual(pagerank({"a": {"b": 0.0}, "b": {"a": 0.0}}, "a"), [])

    def test_zero_weight_neighbors_are_not_returned(self):
        g = {"a": {"b": 1.0, "c": 0.0}, "b": {"a": 1.0}, "c": {"a": 0.0}}
        self.assertEqual(pagerank(g, "a"), ["b"])

    def test_unknown_anchor_returns_nothing(self):
        self.assertEqual(pagerank(build(), "missing"), [])

    def test_pagerank_reaches_two_hops(self):
        g = build(imports={("route", "service"), ("service", "validator")})
        self.assertEqual(pagerank(g, "validator"), ["service", "route"])

    def test_large_commits_count_less_per_pair(self):
        g = build(history=[{"a", "b"}, {"a", "c", "d"}])
        self.assertEqual((g["a"]["b"], g["a"]["c"]), (1.0, 0.5))

    def test_ties_are_alphabetical_and_anchor_is_excluded(self):
        self.assertEqual(ranked({"c": 1, "b": 1, "a": 9}, "a"), ["b", "c"])

    def test_imports_and_keywords(self):
        files = {"requests/api.py": "from . import sessions\n", "requests/sessions.py": ""}
        self.assertEqual(import_edges(files), {("requests/api.py", "requests/sessions.py")})
        self.assertEqual(keyword(files, "requests/sessions.py"), ["requests/api.py"])

class EvaluateTest(unittest.TestCase):
    """evaluate() on small temporary Git repositories."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)          # also removes Git's read-only files on Windows
        self.repo = tmp.name
        self.git("init", "-q")

    def git(self, *args):
        settings = ["user.name=test", "user.email=test@example.invalid",
                    "commit.gpgsign=false", "core.autocrlf=false", f"core.hooksPath={os.devnull}"]
        options = [x for s in settings for x in ("-c", s)]
        return subprocess.run(["git", "-C", self.repo, *options, *args],
                              capture_output=True, check=True).stdout.decode("utf-8").strip()

    def commit(self, **sources):
        """Write requests/<name>.py for each argument, commit, and return the hash."""
        folder = Path(self.repo, "requests")
        folder.mkdir(exist_ok=True)
        for name, source in sources.items():
            (folder / f"{name}.py").write_bytes(source.encode("utf-8"))
        self.git("add", "-A")
        self.git("commit", "-qm", "change")
        return self.git("rev-parse", "HEAD")

    def scores(self, sha):
        """One {method: Recall@5} row per query of commit `sha`."""
        return [row for commit, row in evaluate(self.repo, 10)[0] if commit == sha]

    def test_no_method_sees_the_test_commit_or_later(self):
        self.commit(a="x = 0\n", b="x = 0\n")
        test = self.commit(a="from . import b\n", b="x = 1  # a\n")    # links a and b
        self.commit(a="from . import b\nx = 2\n", b="x = 2  # a\n")     # and so does the future
        rows = self.scores(test)
        self.assertEqual(len(rows), 2)
        for row in rows:
            for method in ("keyword", "import neighbors", "import + PageRank",
                           "co-edit neighbors", "co-edit + PageRank", "both + PageRank"):
                self.assertEqual(row[method], 0, method)

    def test_co_edit_neighbors_use_earlier_commits(self):
        self.commit(a="x = 0\n", b="x = 0\n")          # root commit: not counted as history
        self.commit(a="x = 1\n", b="x = 1\n")
        test = self.commit(a="x = 2\n", b="x = 2\n")
        self.assertEqual([row["co-edit neighbors"] for row in self.scores(test)], [1, 1])

    def test_non_ascii_source_does_not_crash(self):
        # The UTF-8 bytes of this text include 0x8f, which cp1252 cannot decode.
        self.commit(a='s = "имя и пароль"\n', b="x = 0\n")
        test = self.commit(a='s = "имя и пароль"\nx = 1\n', b="x = 1\n")
        self.assertEqual(len(self.scores(test)), 2)

if __name__ == "__main__":
    unittest.main()
