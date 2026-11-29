#!/usr/bin/env python3
"""Build docs/ideas.db (SQLite) + docs/IDEAS.md from the idea parts.

Subcommands:
  build              rebuild the DB + markdown
  stats              category/status summary
  query WHERE-clause  e.g. query "yield_class='high' AND status='proposed'"
"""
import sqlite3, os, sys, importlib.util, argparse, textwrap
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

IDEAS = []
for _n in ("ideas_part1", "ideas_part2", "ideas_part3", "ideas_part4", "ideas_part5"):
    _mod = _load(_n)
    _lst = [getattr(_mod, a) for a in dir(_mod) if a.startswith("IDEAS_P")]
    assert _lst, f"{_n}: no IDEAS_P* list found"
    IDEAS.extend(_lst[0])

FIELDS = ["id","cat","title","desc","inspiration","status","yield_class",
          "cost_class","gpu_h","offload","depends","evidence"]

CATS = {
    "objectives": "Training objectives & losses",
    "architecture": "Architecture & serving",
    "data": "Data",
    "search": "Search",
    "serving": "Serving & quantization",
    "evaluation": "Evaluation & measurement",
    "deployment": "Deployment & ops",
    "selfplay": "Self-play & curriculum",
    "infra": "Infra & MLOps",
    "analysis": "Analysis & diagnostics",
}

def rows():
    seen = set()
    for t in IDEAS:
        d = dict(zip(FIELDS, t))
        assert d["id"] not in seen, f"duplicate id {d['id']}"
        assert d["cat"] in CATS, f"unknown category {d['cat']}"
        seen.add(d["id"])
        d["desc"] = " ".join(d["desc"].split())
        yield d

def cmd_build(a):
    os.makedirs(os.path.dirname(os.path.abspath(a.db)), exist_ok=True)
    con = sqlite3.connect(a.db)
    con.execute("DROP TABLE IF EXISTS ideas")
    con.execute("""CREATE TABLE ideas (
        id TEXT PRIMARY KEY, category TEXT, cat_name TEXT, title TEXT,
        description TEXT, inspiration TEXT, status TEXT, yield_class TEXT,
        cost_class TEXT, gpu_hours REAL, offload TEXT, depends_on TEXT,
        evidence TEXT)""")
    n = 0
    for d in rows():
        con.execute("INSERT INTO ideas VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (d["id"], d["cat"], CATS[d["cat"]], d["title"], d["desc"],
                     d["inspiration"], d["status"], d["yield_class"],
                     d["cost_class"], d["gpu_h"], d["offload"], d["depends"],
                     d["evidence"]))
        n += 1
    con.commit()
    print(f"db: {a.db} ({n} ideas)")

    # markdown catalog grouped by category
    lines = ["# Idea catalog", "",
             f"{n} ideas across {len(CATS)} categories. Source: tools/ideas_db.py.",
             "Status legend: proposed / gated / in-progress / tested-pass / tested-fail.",
             ""]
    by_cat = {}
    for d in rows():
        by_cat.setdefault(d["cat"], []).append(d)
    for cat, name in CATS.items():
        items = by_cat.get(cat, [])
        if not items:
            continue
        lines += [f"## {name} ({len(items)})", ""]
        for d in items:
            dep = f" depends: {d['depends']}" if d["depends"] else ""
            ev = f" evidence: {d['evidence']}" if d["evidence"] else ""
            lines += [f"- **{d['id']} — {d['title']}** [{d['status']}; "
                      f"yield {d['yield_class']}; cost {d['cost_class']}; "
                      f"{d['gpu_h']:.0f} GPUh; offload {d['offload']}{dep}] — "
                      f"{d['desc']} _Inspiration: {d['inspiration']}.{ev}_"]
        lines.append("")
    os.makedirs(os.path.join(REPO, "docs"), exist_ok=True)
    md = os.path.join(REPO, a.md) if not os.path.isabs(a.md) else a.md
    with open(md, "w") as f:
        f.write("\n".join(lines))
    print(f"md: {md}")

def cmd_stats(a):
    cats, st, yc = Counter(), Counter(), Counter()
    for d in rows():
        cats[d["cat"]] += 1; st[d["status"]] += 1; yc[d["yield_class"]] += 1
    print(f"total: {sum(cats.values())}")
    print("by category:", dict(cats))
    print("by status:", dict(st))
    print("by yield:", dict(yc))

def cmd_query(a):
    where = " ".join(a.criteria) or "1=1"
    if "ORDER BY" not in where.upper():
        where += " ORDER BY gpu_hours ASC"
    con = sqlite3.connect(a.db)
    try:
        sql = (f"SELECT id, cat_name, title, status, yield_class, "
               f"cost_class, offload, gpu_hours FROM ideas WHERE {where}")
        cur = con.execute(sql)
        for r in cur:
            print(f"{r[0]}  [{r[2]}]  status={r[3]} yield={r[4]} cost={r[5]} "
                  f"offload={r[6]} gpuh={r[7]:.0f}")
        print(f"({cur.rowcount if cur.rowcount >= 0 else 'n/a'} rows)")
    except sqlite3.OperationalError as e:
        print(f"query error: {e}\nSQL WAS: {sql}")
        sys.exit(2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "stats", "query"])
    ap.add_argument("criteria", nargs="*", default=[])
    ap.add_argument("--db", default=os.path.join(REPO, "docs", "ideas.db"))
    ap.add_argument("--md", default="IDEAS.md")
    a = ap.parse_args()
    if a.cmd == "build": cmd_build(a)
    elif a.cmd == "stats": cmd_stats(a)
    else: cmd_query(a)

if __name__ == "__main__":
    main()
