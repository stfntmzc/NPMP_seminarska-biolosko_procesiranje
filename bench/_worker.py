"""Delovni proces: nalozi model Antimony in ga simulira po protokolu naloge.

Zaganja ga bench/simulate.py kot samostojen proces. Bere request.json,
pise result.json in result.npz v imenik, ki ga dobi kot argument.
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

def consumed_species(r, info: dict) -> tuple[list[str], bool]:
    """Zvrsti z vsaj eno reakcijo, ki jih porablja (razgradnja).

    Druga vrednost pove, ali je bilo stehiometrijo sploh mogoce prebrati.
    Prazen seznam pomeni "nobena zvrst nima razgradnje" in to je nekaj
    drugega kot "nismo mogli prebrati" -- lint mora znati lociti.
    """
    try:
        import numpy as np

        mat = np.asarray(r.getFullStoichiometryMatrix())
        imena = list(info["floating"])
        if mat.ndim != 2 or mat.shape[0] != len(imena):
            return [], False
        return [n for i, n in enumerate(imena) if float(np.min(mat[i, :])) < -1e-12], True
    except Exception:
        return [], False

def main() -> int:
    wd = Path(sys.argv[1])
    req = json.loads((wd / "request.json").read_text(encoding="utf-8"))
    res = {"ok": False, "error": None, "error_kind": None}

    def finish(code: int = 0) -> int:
        (wd / "result.json").write_text(json.dumps(res), encoding="utf-8")
        return code

    import numpy as np
    import tellurium as te

    # --- 1) prevajanje Antimony -> SBML -> roadrunner ---
    try:
        r = te.loada(req["model_text"])
    except Exception as exc:
        res["error"], res["error_kind"] = str(exc)[:3000], "load"
        return finish()

    info = {
        "floating": list(r.getFloatingSpeciesIds()),
        "boundary": list(r.getBoundarySpeciesIds()),
        "parameters": list(r.getGlobalParameterIds()),
        "reactions": list(r.getReactionIds()),
    }
    res["model_info"] = info
    res["parameter_values"] = {p: float(r[p]) for p in info["parameters"]}
    res["consumed"], res["stoich_ok"] = consumed_species(r, info)

    # --- 2) ali ima model zahtevana imena vhodov in izhodov? ---
    inputs, outputs = req["inputs"], req["outputs"]
    zvrsti = set(info["floating"]) | set(info["boundary"])
    manjka_vhod = [n for n in inputs if n not in zvrsti | set(info["parameters"])]
    manjka_izhod = [n for n in outputs if n not in zvrsti]
    if manjka_vhod or manjka_izhod:
        res["error_kind"] = "interface"
        res["error"] = (f"manjkajoci vhodi: {manjka_vhod}, manjkajoci izhodi: {manjka_izhod}; "
                        f"model ima plavajoce={info['floating']}, mejne={info['boundary']}, "
                        f"parametre={info['parameters']}")
        return finish()

    # vhod, ki je po nesreci plavajoca zvrst, pripnemo na konstanto
    for n in inputs:
        if n in info["floating"]:
            try:
                r.setBoundary(n, True)
            except Exception:
                pass

    belezi = [c for c in info["floating"] + info["boundary"] if c not in inputs]
    belezi = list(dict.fromkeys(list(outputs) + belezi))
    izbor = ["time"] + belezi

    try:
        r.integrator = "cvode"
        r.integrator.absolute_tolerance = 1e-8
        r.integrator.relative_tolerance = 1e-8
    except Exception:
        pass

    # --- 3) simulacija po korakih ---
    casi, stolpci, rezine = [], {k: [] for k in belezi}, []
    zamik, i = 0.0, 0
    try:
        for korak in req["steps"]:
            if req["reset_between_steps"]:
                r.reset()
            for ime, vrednost in korak["inputs"].items():
                r[ime] = float(vrednost)
            arr = np.array(r.simulate(0.0, float(korak["duration"]),
                                      int(korak["n_points"]), selections=izbor))
            if not np.all(np.isfinite(arr)):
                raise RuntimeError("simulacija je vrnila NaN ali neskoncno vrednost")
            casi.append(arr[:, 0] + zamik)
            for j, k in enumerate(belezi, start=1):
                stolpci[k].append(arr[:, j])
            rezine.append([i, i + arr.shape[0]])
            i += arr.shape[0]
            zamik += float(korak["duration"])
    except Exception as exc:
        res["error"], res["error_kind"] = str(exc)[:3000], "simulation"
        return finish()

    np.savez_compressed(wd / "result.npz", time=np.concatenate(casi),
                        **{k: np.concatenate(v) for k, v in stolpci.items()})
    res["ok"] = True
    res["recorded"] = belezi
    res["step_slices"] = rezine
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())