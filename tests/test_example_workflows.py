"""Regression test verifying all 8 examples/*.json workflows match current nodes.py INPUT_TYPES()."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def _load_pkg():
    sys.path.insert(0, str(ROOT.parent))
    name = "magi2_w4a8_wf_audit"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _split_inputs(cls):
    it = cls.INPUT_TYPES()
    links: list[tuple[str, str, str]] = []
    widgets: list[tuple[str, object, dict, str]] = []
    for sec in ("required", "optional"):
        for name, cfg in (it.get(sec) or {}).items():
            typ = cfg[0]
            opts = cfg[1] if len(cfg) > 1 and isinstance(cfg[1], dict) else {}
            is_widget = isinstance(typ, list) or (isinstance(typ, str) and typ in WIDGET_TYPES)
            if is_widget:
                widgets.append((name, typ, opts, sec))
                if name == "seed" and opts.get("control_after_generate", True) is not False:
                    widgets.append(("control_after_generate", ["fixed", "increment", "decrement", "randomize"], {}, sec))
            else:
                links.append((name, str(typ), sec))
    return links, widgets


def main() -> int:
    had_torch = "torch" in sys.modules
    mod = _load_pkg()
    torch_loaded = ("torch" in sys.modules) and not had_torch
    print(f"torch loaded on import?: {torch_loaded}")
    assert not torch_loaded, "Importing MAGI-2 package must stay lazy (no torch import)."

    class_map = mod.NODE_CLASS_MAPPINGS
    wf_files = sorted(EXAMPLES.glob("*.json"))
    assert len(wf_files) == 8, f"Expected 8 example workflows, found {len(wf_files)}"

    errors: list[str] = []
    for wf_path in wf_files:
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        if "nodes" in wf:
            for node in wf["nodes"]:
                nt = node.get("type")
                if nt not in class_map:
                    continue
                links, widgets = _split_inputs(class_map[nt])
                wv = node.get("widgets_values", [])
                if len(wv) != len(widgets):
                    errors.append(
                        f"{wf_path.name} node #{node['id']} ({nt}): widgets_values has {len(wv)}, expected {len(widgets)}"
                    )
                else:
                    for idx, (val, (wname, typ, _, _)) in enumerate(zip(wv, widgets)):
                        if isinstance(typ, list) and val not in typ:
                            errors.append(
                                f"{wf_path.name} node #{node['id']} ({nt}) widget[{idx}] {wname}: {val!r} not in {typ}"
                            )
                present_links = {inp.get("name") for inp in node.get("inputs", [])}
                for lname, _ltyp, _sec in links:
                    if lname not in present_links:
                        errors.append(
                            f"{wf_path.name} node #{node['id']} ({nt}): missing linkable input port {lname!r}"
                        )
        else:
            for nid, node in wf.items():
                nt = node.get("class_type")
                if nt not in class_map:
                    continue
                it = class_map[nt].INPUT_TYPES()
                all_inputs = {**(it.get("required") or {}), **(it.get("optional") or {})}
                req_keys = set((it.get("required") or {}).keys())
                opt_widget_keys = {
                    k
                    for k, cfg in (it.get("optional") or {}).items()
                    if isinstance(cfg[0], list) or (isinstance(cfg[0], str) and cfg[0] in WIDGET_TYPES)
                }
                present = node.get("inputs", {})
                present_keys = set(present.keys())
                for k in sorted(req_keys - present_keys):
                    errors.append(f"{wf_path.name} node #{nid} ({nt}): missing required input {k!r}")
                for k in sorted(opt_widget_keys - present_keys):
                    errors.append(f"{wf_path.name} node #{nid} ({nt}): missing optional widget {k!r}")
                for k in sorted(present_keys - set(all_inputs.keys())):
                    errors.append(f"{wf_path.name} node #{nid} ({nt}): unknown input {k!r}")
                for k, val in present.items():
                    if k in all_inputs and isinstance(all_inputs[k][0], list) and not isinstance(val, list):
                        if val not in all_inputs[k][0]:
                            errors.append(
                                f"{wf_path.name} node #{nid} ({nt}) {k}: {val!r} not in {all_inputs[k][0]}"
                            )

    if errors:
        print("WORKFLOW AUDIT FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"OK: {len(wf_files)}/{len(wf_files)} example workflows match current nodes.py INPUT_TYPES()!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
