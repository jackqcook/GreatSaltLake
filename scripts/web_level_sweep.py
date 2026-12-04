"""Central model run (HYSPLIT transport, 2022 weather) at a dense set of constant
lake levels, for the interactive lake-level explorer (web/gsl_explorer).

Same chain and parameters as run_model.py's lake-level scenarios (Stage 5); the
only addition is that per-cell emission and per-zone valley arrival are kept for
every level so the explorer can map where the dust comes from.

Output: data/interim/web/level_sweep.npz"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from gsl_dust import decisions, hysplit_transport, model, params
from gsl_dust.config import DATA_INTERIM

import run_model  # scripts/ is on sys.path when run as a script

OUT = DATA_INTERIM / "web" / "level_sweep.npz"
# Storm windows replayed in the explorer (UTC, hourly, [start, end)): the three biggest
# arrival days of 2022.
STORMS = {"apr5": ("2022-04-05 07:00", "2022-04-05 19:00"), "may3": ("2022-05-02 22:00", "2022-05-03 10:00"),
          "may20": ("2022-05-19 19:00", "2022-05-20 09:00")}
_W = {}


def _init():
    setup, _ = run_model.build_setup()
    start, end = pd.Timestamp(decisions.SIM_START), pd.Timestamp(decisions.SIM_END)
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    _W.update(setup=setup, start=start, end=end, hours=hours,
              hys=hysplit_transport.Transfer(hours, setup.n_zones))


def _level(ft):
    s, hys = _W["setup"], _W["hys"]
    res = model.run(s, run_model.levels_constant(_W["hours"], ft), params.central(), _W["start"], _W["end"], hysplit=hys)
    e_zone = res.diagnostics["e_zone"]
    w = hys.mass * e_zone[hys.rel, hys.zone]
    inside = hys.ent < len(_W["hours"])
    arrived_zone = np.bincount(hys.zone[inside], w[inside], s.n_zones)
    return dict(level=ft, R_kg=float(res.R[-1]), R_As_kg=float(res.R_As[-1]),
                emitted_cell=res.per_cell["emitted"].astype(np.float32),
                emitted_zone=e_zone.sum(0).astype(np.float32), arrived_zone=arrived_zone.astype(np.float32),
                exposed_km2=float(res.diagnostics["exposed_km2"].mean()),
                emitting_km2=float(res.diagnostics["emitting_km2"].mean()),
                monthly_t=pd.Series(res.r_rate, index=res.hours).resample("MS").sum().to_numpy() / 1e3,
                **{f"storm_{k}_e_zone": e_zone[_win(a, b)].astype(np.float32) for k, (a, b) in STORMS.items()},
                **{f"storm_{k}_arrival": res.r_rate[_win(a, b)].astype(np.float32) for k, (a, b) in STORMS.items()})


def _win(a, b):
    h0 = _W["hours"][0]
    i0 = int((pd.Timestamp(a, tz="UTC") - h0) / pd.Timedelta(hours=1))
    i1 = int((pd.Timestamp(b, tz="UTC") - h0) / pd.Timedelta(hours=1))
    return slice(i0, i1)


def main(lo, hi, step, workers):
    levels = np.round(np.arange(lo, hi + step / 2, step), 2).tolist()
    for extra in decisions.SCENARIO_LEVELS_NGVD29_FT.values():
        if extra not in levels:
            levels.append(extra)
    levels.sort()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        out = []
        for r in ex.map(_level, levels):
            print(f"{r['level']:.1f} ft: {r['R_kg'] / 1e3:.1f} t dust, {r['R_As_kg']:.2f} kg As", flush=True)
            out.append(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    zone_of_cell = run_model.build_setup()[0].zone_of_cell
    np.savez(OUT, level=np.array([r["level"] for r in out]),
             R_kg=np.array([r["R_kg"] for r in out]), R_As_kg=np.array([r["R_As_kg"] for r in out]),
             emitted_cell=np.stack([r["emitted_cell"] for r in out]),
             emitted_zone=np.stack([r["emitted_zone"] for r in out]),
             arrived_zone=np.stack([r["arrived_zone"] for r in out]),
             exposed_km2=np.array([r["exposed_km2"] for r in out]),
             emitting_km2=np.array([r["emitting_km2"] for r in out]),
             monthly_t=np.stack([r["monthly_t"] for r in out]), zone_of_cell=zone_of_cell,
             **{k: np.stack([r[k] for r in out]) for k in out[0] if k.startswith("storm_")})
    print("wrote", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=float, default=4185.0)
    ap.add_argument("--hi", type=float, default=4210.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    main(a.lo, a.hi, a.step, a.workers)
