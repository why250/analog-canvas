#!/usr/bin/env python3
"""Generic headless importer: cktir-flow SketchGeometryLock (.geom.json) -> analog-canvas (.icproj.json, SVG, PNG).

Zero chip-specific dependencies. Uses native analog-canvas symbols (vdd-port, ground, port,
battery, current-source), skips implicit bulk/substrate ties (B/SUB) on primitive devices,
routes multi-pin nets via Prim's spatial Minimum Spanning Tree (MST), and applies the
`textbook` label preset before exporting SVG/PNG.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

POWER_NETS = frozenset({"vdd", "vdd18", "vdd_a", "vdda", "avdd", "vdd_hv", "vdd_io", "vdd_core", "vcc", "vpwr", "nw"})
GROUND_NETS = frozenset({"vss", "gnd", "0", "sub", "sub!", "vssa", "avss", "ref", "vss_io", "vss_core", "vgnd"})

BUILTIN_SYMBOL_MAP = {
    "nmos": "nmos",
    "pmos": "pmos",
    "res": "resistor",
    "cap": "capacitor",
    "ind": "inductor",
    "diode": "diode",
    "vsrc": "battery",
    "isrc": "current-source",
    "npn": "npn",
    "pnp": "pnp",
}

_DEFAULT_PASSIVE_VALUE = {
    "res": "1k",
    "cap": "100f",
    "ind": "1n",
}


def is_power_net(net: str) -> bool:
    low = net.lower()
    return low in POWER_NETS or low.startswith("vdd")


def is_ground_net(net: str) -> bool:
    low = net.lower()
    return low in GROUND_NETS or low.startswith("vss")


def _snap10(val: float) -> int:
    return int(round(val / 10.0)) * 10


def _clean_spice_value(val: str | None, default: str) -> str:
    if not val:
        return default
    v = val.strip()
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+|[fFpPnNuUmMkKgGtT]|meg|MEG)?", v):
        return v
    if v.startswith("{") and v.endswith("}"):
        return v
    return default


def _orient_to_ac(orient: str, kind: str) -> tuple[int, str]:
    if kind in ("res", "cap", "ind", "diode"):
        if orient == "R90":
            return 270, "none"
        if orient == "R270":
            return 90, "none"
        if orient == "R180":
            return 180, "none"
        return 0, "none"
    if orient == "MY":
        return 0, "horizontal"
    if orient == "MX":
        return 0, "vertical"
    if orient == "R90":
        return 90, "none"
    if orient == "R180":
        return 180, "none"
    if orient == "R270":
        return 270, "none"
    return 0, "none"


def _ac_pin_name(kind: str, pin: str) -> str:
    if kind == "port":
        return "P"
    if kind in ("res", "cap", "ind"):
        return "1" if pin in ("P", "1", "a") else "2"
    if kind == "diode":
        return "A" if pin in ("A", "P") else "K"
    if kind in ("nmos", "pmos", "npn", "pnp"):
        return pin.upper()
    if kind in ("vsrc", "isrc"):
        return "+" if pin in ("P", "+") else "-"
    return pin


def _run_cli(cli_path: Path, env: dict[str, str], *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(["node", str(cli_path), *args], capture_output=True, text=True, env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"canvas-local.mjs {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
    return res


def _prim_mst_edges(
    endpoints: list[tuple[str, str]],
    pos_map: dict[str, tuple[int, int]],
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    if len(endpoints) < 2:
        return []
    remaining = list(endpoints)
    visited = [remaining.pop(0)]
    edges: list[tuple[tuple[str, str], tuple[str, str]]] = []
    while remaining:
        best_d = 10**18
        best_pair: tuple[tuple[str, str], tuple[str, str]] | None = None
        best_idx = 0
        for v in visited:
            vx, vy = pos_map.get(v[0], (0, 0))
            for idx, r in enumerate(remaining):
                rx, ry = pos_map.get(r[0], (0, 0))
                d = abs(vx - rx) + abs(vy - ry)
                if d < best_d:
                    best_d = d
                    best_pair = (v, r)
                    best_idx = idx
        assert best_pair is not None
        visited.append(remaining.pop(best_idx))
        edges.append(best_pair)
    return edges


def import_geom_lock(
    geom_path: Path,
    out_dir: Path,
    *,
    process: str = "sky130",
    scale: float = 1.5,
    cli_path: Path | None = None,
) -> dict[str, Path]:
    """Import a cktir-flow v2 .geom.json lockfile into analog-canvas and export icproj/SVG/PNG."""
    cli = cli_path or (Path(__file__).resolve().parent / "canvas-local.mjs")
    env = dict(os.environ)
    raw = json.loads(geom_path.read_text(encoding="utf-8"))
    mod_name = str(raw["module_name"])
    elements: list[dict[str, Any]] = raw.get("elements", [])
    markers: list[dict[str, Any]] = raw.get("markers", [])
    stubs: list[list[Any]] = raw.get("stubs", [])
    wires: list[list[Any]] = raw.get("wires", [])

    # Reconstruct pin -> net bindings from markers, stubs, and routed wires,
    # skipping implicit bulk/substrate pins (B/SUB) on primitive devices.
    pin_coord_to_refpin: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for el in elements:
        ref = str(el["ref"])
        kind = str(el.get("kind", "subckt"))
        is_prim = not el.get("is_instance") and kind in ("nmos", "pmos", "res", "cap", "ind")
        for pname, pt in el.get("pins", []):
            if is_prim and str(pname).upper() in ("B", "SUB"):
                continue
            pin_coord_to_refpin.setdefault((int(pt[0]), int(pt[1])), []).append((ref, str(pname)))

    taps_by_net: dict[str, list[tuple[str, str]]] = {}

    def _add_tap(net: str, pt: tuple[int, int]) -> None:
        for ref, pname in pin_coord_to_refpin.get(pt, ()):
            bucket = taps_by_net.setdefault(net, [])
            if (ref, pname) not in bucket:
                bucket.append((ref, pname))

    for mk in markers:
        a = mk.get("anchor")
        if a:
            _add_tap(str(mk["net"]), (int(a[0]), int(a[1])))
    for st in stubs:
        net, p0, _p1 = st[0], st[1], st[2]
        _add_tap(str(net), (int(p0[0]), int(p0[1])))
    for w_entry in wires:
        net, segs = str(w_entry[0]), w_entry[1]
        for x1, y1, x2, y2 in segs:
            _add_tap(net, (int(x1), int(y1)))
            _add_tap(net, (int(x2), int(y2)))

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"ac_import_{mod_name}_") as tmp:
        ws = Path(tmp) / mod_name
        _run_cli(cli, env, "new", str(ws), "--name", mod_name, "--process", process)

        # 1. Create child cells for hierarchical instances or unsupported device kinds (skip port elements)
        child_defs: dict[str, list[str]] = {}
        for el in elements:
            kind = str(el.get("kind", "subckt"))
            if kind == "port":
                continue
            if el.get("is_instance") or kind not in BUILTIN_SYMBOL_MAP:
                cid = str(el.get("module_name") or f"dev_{kind}")
                pnames = [str(p[0]) for p in el.get("pins", [])]
                if cid not in child_defs or len(pnames) > len(child_defs[cid]):
                    child_defs[cid] = pnames

        if child_defs:
            f01 = ws / "01_cells.json"
            f01.write_text(json.dumps({"actions": [{"kind": "create-cell", "id": c, "name": c} for c in child_defs]}, indent=2))
            _run_cli(cli, env, "apply", str(ws), str(f01))
            for idx, (cid, ports) in enumerate(child_defs.items()):
                half = max(1, (len(ports) + 1) // 2)
                acts = []
                for pidx, pt in enumerate(ports):
                    if pidx < half:
                        acts.append({"kind": "place-component", "symbol": "port", "reference": pt, "position": {"x": 40, "y": 60 + pidx * 40}})
                    else:
                        acts.append({"kind": "place-component", "symbol": "port", "reference": pt, "position": {"x": 200, "y": 60 + (pidx - half) * 40}, "rotation": 180})
                fp = ws / f"02_cell_{idx}.json"
                fp.write_text(json.dumps({"actions": acts}, indent=2))
                _run_cli(cli, env, "apply", str(ws), str(fp), "--cell", cid)

        # 2. Place top-level cells, primitive parts, and native signal ports
        top_cells: list[dict[str, Any]] = []
        top_parts: list[dict[str, Any]] = []
        inst_map: dict[str, tuple[str, str]] = {}
        el_pos: dict[str, tuple[int, int]] = {}
        placed_ports: set[str] = set()

        for el in elements:
            ref = str(el["ref"])
            kind = str(el.get("kind", "subckt"))
            cx, cy = _snap10(float(el["x"]) * scale), _snap10(float(el["y"]) * scale)

            if kind == "port":
                pname = ref[5:] if ref.startswith("PORT_") else ref
                if pname in placed_ports or is_power_net(pname) or is_ground_net(pname):
                    continue
                placed_ports.add(pname)
                orient = str(el.get("orient", "R0"))
                rot = 180 if orient == "R180" else (90 if orient == "R90" else (270 if orient == "R270" else 0))
                act: dict[str, Any] = {
                    "kind": "place-component",
                    "symbol": "port",
                    "reference": pname,
                    "position": {"x": cx, "y": cy},
                }
                if rot:
                    act["rotation"] = rot
                top_parts.append(act)
                inst_map[ref] = ("port", pname)
                el_pos[ref] = (cx, cy)
                el_pos[pname] = (cx, cy)
                continue

            el_pos[ref] = (cx, cy)
            if el.get("is_instance") or kind not in BUILTIN_SYMBOL_MAP:
                cid = str(el.get("module_name") or f"dev_{kind}")
                ac_ref = ref if ref.upper().startswith("X") else f"X{ref}"
                inst_map[ref] = ("cell", ac_ref)
                el_pos[ac_ref] = (cx, cy)
                top_cells.append({"kind": "place-cell", "childDocumentId": cid, "reference": ac_ref, "placement": {"position": {"x": cx, "y": cy}}})
            else:
                rot, mirror = _orient_to_ac(str(el.get("orient", "R0")), kind)
                inst_map[ref] = (kind, ref)
                act = {
                    "kind": "place-component",
                    "symbol": BUILTIN_SYMBOL_MAP[kind],
                    "id": ref,
                    "reference": ref,
                    "position": {"x": cx, "y": cy},
                }
                if kind in _DEFAULT_PASSIVE_VALUE:
                    act["parameters"] = {"value": _clean_spice_value(el.get("value"), _DEFAULT_PASSIVE_VALUE[kind])}
                    act["showValue"] = True
                if rot:
                    act["rotation"] = rot
                if mirror != "none":
                    act["mirror"] = mirror
                top_parts.append(act)

        if top_cells:
            f03 = ws / "03_cells.json"
            f03.write_text(json.dumps({"actions": top_cells}, indent=2))
            _run_cli(cli, env, "apply", str(ws), str(f03), "--continue-on-error")
        if top_parts:
            f04 = ws / "04_parts.json"
            f04.write_text(json.dumps({"actions": top_parts}, indent=2))
            _run_cli(cli, env, "apply", str(ws), str(f04), "--continue-on-error")

        # 3. Place native vdd-port / ground symbols + build Prim-MST signal wires
        supply_parts: list[dict[str, Any]] = []
        wire_actions: list[dict[str, Any]] = []
        sup_idx = 0
        for net, taps in sorted(taps_by_net.items()):
            if is_power_net(net) or is_ground_net(net):
                is_pwr = is_power_net(net)
                sym = "vdd-port" if is_pwr else "ground"
                sym_pin = "P" if is_pwr else "0"
                dy = -50 if is_pwr else 60
                for ref, pin in taps:
                    if ref not in inst_map or inst_map[ref][0] == "port":
                        continue
                    sup_idx += 1
                    sid = f"sup_{sup_idx}"
                    ex, ey = el_pos.get(ref, (0, 0))
                    supply_parts.append({"kind": "place-component", "symbol": sym, "id": sid, "position": {"x": ex, "y": ey + dy}})
                    ikind, iref = inst_map[ref]
                    ac_pin = pin if ikind == "cell" else _ac_pin_name(ikind, pin)
                    wire_actions.append({
                        "kind": "connect",
                        "from": {"kind": "pin", "instance": iref, "pin": ac_pin},
                        "to": {"kind": "pin", "instance": sid, "pin": sym_pin},
                    })
            else:
                endpoints = []
                for ref, pin in taps:
                    if ref not in inst_map:
                        continue
                    ikind, iref = inst_map[ref]
                    ac_pin = pin if ikind == "cell" else _ac_pin_name(ikind, pin)
                    if (iref, ac_pin) not in endpoints:
                        endpoints.append((iref, ac_pin))
                for a, b in _prim_mst_edges(endpoints, el_pos):
                    wire_actions.append({
                        "kind": "connect",
                        "from": {"kind": "pin", "instance": a[0], "pin": a[1]},
                        "to": {"kind": "pin", "instance": b[0], "pin": b[1]},
                    })

        if supply_parts:
            f04b = ws / "04b_supplies.json"
            f04b.write_text(json.dumps({"actions": supply_parts}, indent=2))
            _run_cli(cli, env, "apply", str(ws), str(f04b), "--continue-on-error")
        if wire_actions:
            f05 = ws / "05_wires.json"
            f05.write_text(json.dumps({"actions": wire_actions}, indent=2))
            _run_cli(cli, env, "apply", str(ws), str(f05), "--continue-on-error")

        # 4. Apply textbook label preset and export SVG + PNG + icproj.json
        f06 = ws / "06_labels.json"
        f06.write_text(json.dumps({"actions": [{"kind": "apply-label-preset", "preset": "textbook"}]}, indent=2))
        _run_cli(cli, env, "apply", str(ws), str(f06), check=False)

        _run_cli(cli, env, "svg", str(ws))
        _run_cli(cli, env, "png", str(ws))
        outputs = {
            "icproj": out_dir / f"{mod_name}.icproj.json",
            "svg": out_dir / f"{mod_name}.svg",
            "png": out_dir / f"{mod_name}.png",
        }
        shutil.copy2(ws / "project.icproj.json", outputs["icproj"])
        shutil.copy2(ws / "schematic.svg", outputs["svg"])
        shutil.copy2(ws / "schematic.png", outputs["png"])
        return outputs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geom_json", type=Path, help="Path to a cktir-flow v2 .geom.json lockfile.")
    ap.add_argument("--out-dir", type=Path, default=Path("out_analog_canvas"), help="Destination directory.")
    ap.add_argument("--process", default="sky130", help="Target PDK process name (default: sky130).")
    ap.add_argument("--scale", type=float, default=1.5, help="Coordinate scale factor from 10*Z^2 grid (default: 1.5).")
    args = ap.parse_args(argv)

    outs = import_geom_lock(args.geom_json, args.out_dir, process=args.process, scale=args.scale)
    for k, p in outs.items():
        print(f"[OK] {k}: {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
