#!/usr/bin/env python3
"""Build a project's two code pages: flow.html (one screen, the main steps) and code_map.html (everything).

    python3 scripts/code_map.py colbert-vs-quail     # writes both to colbert-vs-quail/explorers/

Functions, constants and imports are read from the code with ast (stdlib only). Which files each
script reads and writes comes from <project>/pipeline.json, so update that when a script changes.
The steps in flow.html come from "flow" in the same file. The code_map.html viewer is adapted from logistics-playground.
"""
import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(project, *args):
    return subprocess.run(["git", *args], cwd=project, capture_output=True, text=True)


def is_def(node):
    return isinstance(node, ast.FunctionDef)


def is_docstring(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def source(nodes, lines):
    # A set, because several statements can share one line.
    keep = sorted({i for n in nodes for i in range(n.lineno - 1, n.end_lineno)})
    return textwrap.dedent("\n".join(lines[i] for i in keep))


def names_in(nodes):
    found = [n for node in nodes for n in ast.walk(node)]
    return ({n.id for n in found if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            | {f"{n.value.id}.{n.attr}" for n in found if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)})


def constants(node):
    """(name, value) for NAME = literal, and for A, B = literal, literal."""
    for target in node.targets:
        pairs = [(target, node.value)]
        if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(target.elts) == len(node.value.elts):
            pairs = zip(target.elts, node.value.elts)
        for name, value in pairs:
            if isinstance(name, ast.Name) and name.id.isupper() and len(name.id) > 1:
                try:
                    if ast.literal_eval(value) not in ({}, [], ()):
                        yield name.id, ast.unparse(value)
                except ValueError:
                    pass


def build(project):
    spec = json.loads((project / "pipeline.json").read_text())
    order = [s for stage in spec["stages"] for s in stage["scripts"]]
    on_disk = {p.name for p in project.glob("*.py")}
    if set(order) != on_disk or set(order) != set(spec["scripts"]):
        sys.exit(f"pipeline.json and the scripts differ: {sorted(set(order) ^ on_disk | set(order) ^ set(spec['scripts']))}")
    used_files = {f for s in spec["scripts"].values() for f in s.get("reads", []) + s.get("writes", [])}
    if used_files != set(spec["files"]):
        sys.exit(f"pipeline.json file list differs from what scripts use: {sorted(used_files ^ set(spec['files']))}")

    trees = {s: ast.parse((project / s).read_text()) for s in order}
    imports = {}  # script -> {local name: script it comes from}
    for s, tree in trees.items():
        imports[s] = {a.asname or a.name: f"{n.module}.py" for n in ast.walk(tree)
                      if isinstance(n, ast.ImportFrom) and f"{n.module}.py" in trees for a in n.names}
    modules = {s: {a.asname or a.name: f"{a.name}.py" for n in ast.walk(tree) if isinstance(n, ast.Import)
                   for a in n.names if f"{a.name}.py" in trees} for s, tree in trees.items()}  # import x as y
    shared = {(src, name) for names in imports.values() for name, src in names.items()}

    symbols, edges, used_names = {}, {}, {}

    def link(user, used, kind):
        if user != used:
            edges.setdefault((user, used), {"user": user, "used": used, "kind": kind})

    # Symbols: one per script that runs, plus its functions and constants.
    for s in order:
        tree, lines = trees[s], (project / s).read_text().splitlines()
        found, top = [], []
        for node in tree.body:
            if is_def(node):
                body = node.body[1:] if is_docstring(node.body[0]) else node.body
                found.append({"kind": "function", "name": node.name, "params": ast.unparse(node.args),
                              "body": source(body, lines), "doc": ast.get_docstring(node) or "",
                              "entry": any("entrypoint" in ast.unparse(d) for d in node.decorator_list)})
                used_names[f"{s}:{node.name}"] = names_in(node.body)
                continue
            if isinstance(node, ast.Assign):
                name = node.targets[0].id if isinstance(node.targets[0], ast.Name) else None
                if isinstance(node.value, ast.Lambda) and (s, name) in shared:
                    found.append({"kind": "function", "name": name, "params": ast.unparse(node.value.args),
                                  "body": ast.unparse(node.value.body), "doc": ""})
                    used_names[f"{s}:{name}"] = names_in([node.value.body])
                    continue
                found += [{"kind": "constant", "name": n, "value": v if len(v) <= 140 else v[:137] + "...", "doc": ""}
                          for n, v in constants(node)]
            if not is_docstring(node) and not isinstance(node, (ast.Import, ast.ImportFrom)):
                top.append(node)
        info = spec["scripts"][s]
        if info["run"]:
            found.insert(0, {"kind": "script", "name": s, "run": info["run"], "reads": info["reads"], "writes": info["writes"],
                             "imports": sorted({m for m in [*imports[s].values(), *modules[s].values()] if spec["scripts"][m]["run"]}),
                             "body": source(top, lines), "doc": ast.get_docstring(tree) or ""})
            used_names[f"{s}:{s}"] = names_in(top)
        for f in found:
            f["id"], f["module"] = f'{s}:{f["name"]}', s
            symbols[f["id"]] = f

    made_by = {}
    for s in order:
        for f in spec["scripts"][s].get("writes", []):
            made_by.setdefault(f, []).append(s)
    for name, f in spec["files"].items():
        paths = f.get("paths", [name])
        missing = [p for p in paths if not (project / p).exists()] if not f.get("outside") else []
        # all_questions.json is only written by the optional find_rare.py; the rest should be here after a full run
        if missing:
            print("note: not on disk:", *missing)
        ignored = not f.get("outside") and git(project, "check-ignore", "-q", "--no-index", paths[0]).returncode == 0
        symbols[f"file:{name}"] = {"kind": "file", "id": f"file:{name}", "name": name, "module": "files", "doc": f["doc"],
                                   "outside": f.get("outside", False), "ignored": ignored, "madeBy": made_by.get(name, [])}

    # Links. "user" depends on "used".
    for s in order:
        info, me = spec["scripts"][s], f"{s}:{s}"
        for f in info.get("reads", []):
            link(me, f"file:{f}", "reads")
        for f in info.get("writes", []):
            link(f"file:{f}", me, "made by")
        for m in symbols.get(me, {}).get("imports", []):
            link(me, f"{m}:{m}", "imports and runs")
    for name, f in spec["files"].items():
        if "after" in f:
            link(f"file:{name}", f'file:{f["after"]}', "labels rows from")
    for sid, names in used_names.items():
        s = symbols[sid]["module"]
        for n in names:
            module, _, attr = n.partition(".")
            target = f"{modules[s].get(module)}:{attr}" if attr else f"{imports[s].get(n, s)}:{n}"
            if target in symbols:
                link(sid, target, "uses" if symbols[target]["kind"] == "constant" else "calls")
    for sid, s in symbols.items():
        if s.get("entry"):
            link(f'{s["module"]}:{s["module"]}', sid, "calls")

    columns = []
    for i, stage in enumerate(spec["stages"]):
        cards = [{"id": s, "title": s, "items": [k for k, v in symbols.items() if v["module"] == s]} for s in stage["scripts"]]
        files = [f"file:{n}" for n, f in spec["files"].items() if f["stage"] == i]
        cards.append({"id": f"files{i}", "title": "files", "items": files})
        columns.append({"title": stage["title"], "cards": cards})

    listed = set(git(project, "ls-files", "--cached", "--others", "--exclude-standard").stdout.splitlines())
    listed -= {"explorers/code_map.html", "explorers/flow.html"}
    images = [p for p in listed if p.endswith(".png")]  # one line per folder, not one per image
    listed = listed - set(images) | {f"{d}/{sum(p.startswith(d + '/') for p in images)} images" for d in {p.rsplit("/", 1)[0] for p in images}}
    by_path = {p: f"file:{n}" for n, f in spec["files"].items() for p in f.get("paths", [n])}
    tree = file_tree(sorted(listed), by_path, set(order))
    return {"root": project.name, "tree": tree, "columns": columns, "flow": spec["flow"], "cards": spec["cards"], "symbols": symbols, "edges": list(edges.values())}


def file_tree(paths, by_path, scripts):
    root = {}
    for p in paths:
        node, parts = root, p.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = p

    def walk(node):
        out = []
        for name, v in sorted(node.items(), key=lambda kv: (isinstance(kv[1], str), kv[0].lower())):
            if isinstance(v, dict):
                out.append({"name": name, "children": walk(v)})
            elif not name.startswith("."):
                out.append({"name": name, "card": v if v in scripts else None, "symbol": by_path.get(v)})
        return out
    return walk(root)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    project = ROOT / sys.argv[1].rstrip("/")
    data = build(project)
    (project / "explorers").mkdir(exist_ok=True)
    for page in ("flow", "code_map"):
        template = Path(__file__).with_name(f"{page}_template.html").read_text()
        out = project / "explorers" / f"{page}.html"
        out.write_text(template.replace("__TITLE__", project.name).replace("__DATA__", json.dumps(data).replace("<", "\\u003c")))
        print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
