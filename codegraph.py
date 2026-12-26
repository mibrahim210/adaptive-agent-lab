"""Does a small code graph retrieve files that change together better than simple baselines?

Python 3.10+, standard library and git only.

    git clone https://github.com/psf/requests.git
    git -C requests checkout 76dfda3d         # snapshot used for the published numbers
    python codegraph.py requests 100          # evaluate the newest 100 eligible commits

Protocol
- Candidates: .py files directly inside requests/ (or src/requests/) and tests/.
- Eligible commit: non-merge, changes 2 to 8 files that already exist in its first parent.
- For each eligible commit, EVERY method sees only its first parent: file contents and
  candidate files at that revision, and history reachable from it.
- Query: one changed file (the anchor). Target: the other changed files.
- Recall@5 = |top 5 & target| / |target|, averaged over queries.
- The anchor is never returned. Ties break alphabetically. A method that finds fewer
  than 5 files is not topped up.
- src/requests/x.py and requests/x.py count as the same file. No other rename is
  followed. Newly added files are not targets, because no method could return them.
"""
import ast, random, re, subprocess, sys, warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # old docstrings in the parsed code
K, MIN_FILES, MAX_FILES = 5, 2, 8
RESAMPLES, SEED = 5000, 0                      # for the bootstrap interval

def git(repo, *args):
    # Name the encoding: Windows would otherwise decode Git's output as cp1252 and fail.
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, encoding="utf-8", check=True).stdout

def norm(p):
    return p.removeprefix("src/")

def eligible_path(p):
    return re.fullmatch(r"(requests|tests)/\w+\.py", norm(p))

def load(repo, rev, _blobs={}):
    """{path: source} for the candidate files at `rev`."""
    files = {}
    for line in git(repo, "ls-tree", "-r", rev).splitlines():
        meta, path = line.split("\t")
        if eligible_path(path):
            blob = meta.split()[2]
            if blob not in _blobs:
                _blobs[blob] = git(repo, "cat-file", "blob", blob)
            files[norm(path)] = _blobs[blob]
    return files

def read_log(repo):
    """Newest first: (hash, first parent, date, candidate paths touched)."""
    out = git(repo, "log", "--no-merges", "--no-renames", "--format=%x00%H %cs %P", "--name-only", "HEAD")
    for c in out.split("\0")[1:]:
        head, *lines = c.split("\n")
        sha, date, *parents = head.split()
        if parents:
            yield sha, parents[0], date, {norm(p) for p in lines if eligible_path(p)}

# --- graph -----------------------------------------------------------------

def import_edges(files):
    edges = set()
    for path, src in files.items():
        pkg = path.split("/")[0]
        for n in ast.walk(ast.parse(src)):
            mods = []
            if isinstance(n, ast.ImportFrom):
                base = (pkg + "/" if n.level else "") + (n.module or "").replace(".", "/")
                mods = [base] + [f"{base.rstrip('/')}/{a.name}" for a in n.names]
            elif isinstance(n, ast.Import):
                mods = [a.name.replace(".", "/") for a in n.names]
            for m in mods:
                for t in (m + ".py", m.rstrip("/") + "/__init__.py"):
                    if t in files and t != path:
                        edges.add((path, t))
    return edges

def build(imports=(), history=()):
    """g[a][b] = weight. Undirected: every edge is stored both ways."""
    g = defaultdict(lambda: defaultdict(float))
    for a, b in sorted(imports):
        g[a][b] += 1; g[b][a] += 1
    for s in history:
        for a, b in combinations(sorted(s), 2):
            w = 1 / (len(s) - 1)              # big commits say less about each pair
            g[a][b] += w; g[b][a] += w
    return g

def ranked(scores, anchor):
    return sorted((f for f, v in scores.items() if v > 0 and f != anchor),
                  key=lambda f: (-round(scores[f], 12), f))

def pagerank(g, anchor, damping=0.85, iters=50):
    rank = {anchor: 1.0}
    for _ in range(iters):
        nxt = defaultdict(float)
        nxt[anchor] = 1 - damping             # jump back to the anchor
        for n, r in rank.items():
            neighbors = g.get(n, {})
            total = sum(neighbors.values())
            if not total:
                nxt[anchor] += damping * r    # no usable edges: return to the anchor
                continue
            for m, w in neighbors.items():
                nxt[m] += damping * r * w / total
        rank = nxt
    return ranked(rank, anchor)

def keyword(files, anchor):
    pat = re.compile(rf"\b{re.escape(Path(anchor).stem)}\b")
    return ranked({f: len(pat.findall(s)) for f, s in files.items()}, anchor)

# --- evaluation ------------------------------------------------------------

def evaluate(repo, n_test):
    log = list(read_log(repo))
    rows, sizes, dates, returned = [], [], [], Counter()
    for sha, parent, date, touched in log:
        if len(dates) == n_test:
            break
        if len(touched) < MIN_FILES:
            continue
        files = load(repo, parent)
        target = touched & files.keys()
        if not MIN_FILES <= len(target) <= MAX_FILES:
            continue
        past = set(git(repo, "rev-list", parent).split())
        assert sha not in past
        hist = [h for s, _, _, t in log if s in past
                for h in [t & files.keys()] if MIN_FILES <= len(h) <= MAX_FILES]
        imps = import_edges(files)
        pop = Counter(f for h in hist for f in h)
        g_imp, g_co, g_both = build(imps), build(history=hist), build(imps, hist)
        methods = {
            "keyword": lambda a: keyword(files, a),
            "most-edited files": lambda a: ranked(pop, a),
            "import neighbors": lambda a: ranked(g_imp.get(a, {}), a),
            "import + PageRank": lambda a: pagerank(g_imp, a),
            "co-edit neighbors": lambda a: ranked(g_co.get(a, {}), a),
            "co-edit + PageRank": lambda a: pagerank(g_co, a),
            "both + PageRank": lambda a: pagerank(g_both, a),
        }
        for a in sorted(target):
            want, row = target - {a}, {}
            for name, m in methods.items():
                top = m(a)[:K]
                assert a not in top and set(top) <= files.keys()
                row[name] = len(set(top) & want) / len(want)
                returned[name] += len(top)
            rows.append((sha, row))
        sizes.append(len(files)); dates.append(date)
    return rows, sizes, dates, returned

def interval(rows, a, b, n=RESAMPLES):
    """95% percentile bootstrap interval for mean Recall@5 of a minus b, resampling commits."""
    by = defaultdict(list)
    for sha, r in rows:
        by[sha].append(r[a] - r[b])
    groups, rng, out = [(sum(v), len(v)) for v in by.values()], random.Random(SEED), []
    for _ in range(n):
        s = rng.choices(groups, k=len(groups))
        out.append(sum(x for x, _ in s) / sum(c for _, c in s))
    out.sort()
    return out[int(.025 * n)], out[int(.975 * n)]

if __name__ == "__main__":
    repo, n_test = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
    rows, sizes, dates, returned = evaluate(repo, n_test)
    print(f"{len(sizes)} commits ({min(dates)} to {max(dates)}), {len(rows)} queries, "
          f"{min(sizes)}-{max(sizes)} candidate files (median {sorted(sizes)[len(sizes)//2]})")
    for name in rows[0][1]:
        print(f"{name:20} recall@{K} = {sum(r[name] for _, r in rows)/len(rows):.3f}"
              f"   files returned = {returned[name]/len(rows):.2f}")
    mean = lambda name: sum(r[name] for _, r in rows) / len(rows)
    print(f"Differences, 95% percentile bootstrap by commit ({RESAMPLES} resamples, seed {SEED}):")
    for a, b in [("both + PageRank", "keyword"), ("both + PageRank", "most-edited files"),
                 ("co-edit neighbors", "most-edited files"), ("co-edit neighbors", "co-edit + PageRank")]:
        lo, hi = interval(rows, a, b)
        print(f"  {a} minus {b}: {mean(a) - mean(b):+.3f} [{lo:+.3f}, {hi:+.3f}]")
