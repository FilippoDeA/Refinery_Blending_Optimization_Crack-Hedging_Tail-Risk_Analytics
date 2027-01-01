import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_dwsim_stream_rvp(stream_obj, stream_name: str) -> tuple[float, bool]:
    """Ideal Raoult's-Law RVP proxy (PSI) from DWSIM vapor pressures at 100 F (310.95 K)."""
    try:
        compounds = stream_obj.GetPhase("Overall").Compounds
        total_p_sat_pa = 0.0
        total_mole = 0.0

        for _, comp_obj in compounds.items():
            mole_frac = float(comp_obj.MoleFraction)
            if mole_frac <= 0.0:
                continue
            p_sat_pa = comp_obj.ConstantProperties.GetVaporPressure(310.95)
            total_p_sat_pa += mole_frac * float(p_sat_pa[0])
            total_mole += mole_frac

        if total_mole > 0.0:
            rvp_psi = (total_p_sat_pa / total_mole) * 0.000145038
            return round(rvp_psi, 4), False

        print(f"[WARN] {stream_name}: zero total mole fraction; using fallback RVP=5.0")
        return 5.0, True
    except Exception as exc:
        print(f"[WARN] {stream_name}: DWSIM RVP extraction failed ({exc}); using fallback 5.0")
        return 5.0, True


def get_dwsim_stream_ron(stream_obj, stream_name: str) -> tuple[float, bool]:
    """Piecewise PIONA carbon-number RON proxy from DWSIM compound metadata."""
    try:
        compounds = stream_obj.GetPhase("Overall").Compounds
        total_ron = 0.0
        total_mole = 0.0

        for comp_name, comp_obj in compounds.items():
            mole_frac = float(comp_obj.MoleFraction)
            if mole_frac <= 0.0:
                continue

            mw = float(comp_obj.ConstantProperties.Molar_Weight)
            name_lower = comp_name.lower()

            if "benzene" in name_lower or "toluene" in name_lower or "xylene" in name_lower:
                comp_ron = 118.0 if "toluene" in name_lower else 105.0
            elif "cyclo" in name_lower:
                comp_ron = 83.0
            elif (
                name_lower.startswith("i-")
                or "iso" in name_lower
                or "methyl" in name_lower
                or "dimethyl" in name_lower
            ):
                if mw < 60:
                    comp_ron = 102.0
                elif mw < 75:
                    comp_ron = 92.3
                else:
                    comp_ron = 98.0
            else:
                if mw <= 58.15:
                    comp_ron = 93.0
                elif mw <= 100.2:
                    comp_ron = max(0.0, 93.0 - (mw - 58.12) * 2.21)
                else:
                    comp_ron = 0.0

            total_ron += mole_frac * comp_ron
            total_mole += mole_frac

        if total_mole > 0.0:
            return round(total_ron / total_mole, 2), False

        print(f"[WARN] {stream_name}: zero total mole fraction; using fallback RON=85.0")
        return 85.0, True
    except Exception as exc:
        print(f"[WARN] {stream_name}: DWSIM RON extraction failed ({exc}); using fallback 85.0")
        return 85.0, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DWSIM blending specs once offline.")
    parser.add_argument("--dwsim-dir", default=r"C:\Users\filip\AppData\Local\DWSIM")
    parser.add_argument("--flowsheet", default=str(PROJECT_ROOT / "Blending_Model.dwxmz"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "config" / "dwsim_specs.json"))
    args = parser.parse_args()

    # Resolve absolute paths BEFORE os.chdir(dwsim_dir)
    flowsheet_path = str(Path(args.flowsheet).resolve())
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.dwsim_dir not in sys.path:
        sys.path.append(args.dwsim_dir)
    os.environ["PATH"] = args.dwsim_dir + ";" + os.environ.get("PATH", "")
    os.chdir(args.dwsim_dir)

    import clr  # type: ignore
    clr.AddReference("DWSIM.Automation")
    from DWSIM.Automation import Automation3  # type: ignore

    print("1. Initializing DWSIM headless engine...")
    interf = Automation3()
    flowsheet = interf.LoadFlowsheet(flowsheet_path)
    interf.CalculateFlowsheet2(flowsheet)

    stream_names = ["Naphtha", "Reformate", "Alkylate", "Butane"]
    inventories_bbl = [80000.0, 40000.0, 70000.0, 20000.0]
    batch_size_bbl = 100000.0

    rvp_psi, ron_specs, fallback_flags = [], [], {}
    for name in stream_names:
        obj = flowsheet.GetFlowsheetSimulationObject(name).GetAsObject()
        rvp_val, rvp_fb = get_dwsim_stream_rvp(obj, name)
        ron_val, ron_fb = get_dwsim_stream_ron(obj, name)
        rvp_psi.append(rvp_val)
        ron_specs.append(ron_val)
        fallback_flags[name] = {"rvp_fallback": rvp_fb, "ron_fallback": ron_fb}

    payload = {
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "flowsheet_file": Path(flowsheet_path).name,
        "rvp_method": "Raoult ideal mole-fraction avg of DWSIM GetVaporPressure(310.95 K) converted to PSI",
        "ron_method": "Piecewise PIONA carbon-number molar weighting",
        "components": stream_names,
        "rvp_psi": rvp_psi,
        "rvp_index_1_25": [round(math.pow(r, 1.25), 6) for r in rvp_psi],
        "ron_specs": ron_specs,
        "inventories_bbl": inventories_bbl,
        "batch_size_bbl": batch_size_bbl,
        "target_ron_min": 87.0,
        "fallback_flags": fallback_flags,
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved DWSIM specs to {out_path}")
    print(f"  Components: {stream_names}")
    print(f"  RVP (PSI):  {rvp_psi}")
    print(f"  RON:        {ron_specs}")
    print(f"  Fallbacks:  {fallback_flags}")


if __name__ == "__main__":
    main()