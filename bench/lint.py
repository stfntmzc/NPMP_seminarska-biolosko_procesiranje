"""Staticno preverjanje generiranega modela, neodvisno od tega, ali racuna prav.

Preverjamo troje:
  A. obliko in jezik        -- ali je res Antimony in ne Python,
  B. pogodbo iz opisa naloge -- vhodi kot mejne zvrsti z '$', izhodi kot
                                plavajoce zvrsti z eksplicitno razgradnjo,
  C. smiselnost parametrov   -- nenegativne konstante, Hillov koeficient 1-6,
                                razumni velikostni razredi.

Zakaj locen modul: "model se ne prevede" in "vezje racuna napacno" sta
razlicni vrsti neuspeha in ju je v porocilu treba steti locena.

OPOMBA o zapisu vhodov. Opis naloge zahteva mejne zvrsti z vodilnim '$'.
V Antimonyju `$A = 0;` NE ustvari mejne zvrsti, ampak globalni parameter;
mejno zvrst dobimo z `species $A = 0;` ali `const species A = 0;`. Ogrodje
sprejme vse tri oblike, lint pa razliko zabelezi kot OPOZORILO, ne napako --
sicer bi kaznovali modele za past v jeziku namesto za napako v vezju.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .simulate import SimResult
from .tasks import Task

HILL_IMENA = {"n", "nh", "n_h", "hill", "nhill", "hillcoeff", "coop"}
PYTHONIZMI = (
    (re.compile(r"^\s*import\s+\w+", re.M), "koda vsebuje stavek import"),
    (re.compile(r"^\s*def\s+\w+\s*\(", re.M), "koda vsebuje definicijo funkcije Python"),
    (re.compile(r"\bte\.(loada|loadAntimonyModel)\b"), "koda klice Tellurium namesto cistega Antimonyja"),
    (re.compile(r"^\s*print\s*\(", re.M), "koda vsebuje klic print()"),
)


@dataclass
class LintReport:
    errors: list[str] = field(default_factory=list)     # krsitve pogodbe naloge
    warnings: list[str] = field(default_factory=list)   # smiselnost, slog
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return sum(1 for v in self.checks.values() if v) / len(self.checks) if self.checks else 0.0

    @property
    def clean(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"score": self.score, "clean": self.clean,
                "errors": self.errors, "warnings": self.warnings, "checks": self.checks}


def lint(code: str, task: Task, sim: SimResult | None = None) -> LintReport:
    rep = LintReport()
    checks, errors, warnings = rep.checks, rep.errors, rep.warnings

    # ---------- A. oblika in jezik ----------
    checks["ovojnica_model_end"] = bool(re.search(r"\bmodel\b", code) and re.search(r"\bend\b", code))
    if not checks["ovojnica_model_end"]:
        errors.append("manjka ovojnica 'model ime() ... end'")

    najdeni = [msg for rx, msg in PYTHONIZMI if rx.search(code)]
    checks["brez_python_kode"] = not najdeni
    errors.extend(najdeni)

    # Antimony ne dovoli kineticnega zakona cez vec vrstic
    prelomi = [i + 1 for i, ln in enumerate(code.splitlines())
               if ln.strip().startswith(("+", "*", "/")) and not ln.strip().startswith("//")]
    checks["kineticni_zakoni_enovrsticni"] = not prelomi
    if prelomi:
        warnings.append(f"izraz se morda nadaljuje v naslednjo vrstico (vrstice {prelomi[:5]})")

    # ---------- B. pogodba naloge ----------
    z_dolarjem, s_const, nedeklarirani = [], [], []
    for ime in task.inputs:
        if re.search(rf"(?m)^\s*(species\s+)?\${re.escape(ime)}\b", code):
            z_dolarjem.append(ime)
        elif re.search(rf"(?m)^\s*const\s+species\s+{re.escape(ime)}\b", code):
            s_const.append(ime)
        else:
            nedeklarirani.append(ime)

    checks["vhodi_deklarirani"] = not nedeklarirani
    if nedeklarirani:
        errors.append(f"vhodi niso deklarirani kot konstantni: {nedeklarirani}")
    if s_const:
        warnings.append(f"vhodi zapisani kot 'const species' namesto z '$': {s_const}")

    if sim is not None and sim.model_info:
        plavajoce = set(sim.model_info.get("floating", []))
        parametri = set(sim.model_info.get("parameters", []))

        kot_parameter = [n for n in task.inputs if n in parametri]
        checks["vhodi_so_mejne_zvrsti"] = not kot_parameter
        if kot_parameter:
            warnings.append(
                f"vhodi so se prevedli v parametre, ne v mejne zvrsti: {kot_parameter} "
                "(v Antimonyju '$A = 0;' da parameter; mejno zvrst da 'species $A = 0;')")

        ni_plavajoc = [o for o in task.outputs if o not in plavajoce]
        checks["izhodi_so_plavajoce_zvrsti"] = not ni_plavajoc
        if ni_plavajoc:
            errors.append(f"izhodi niso plavajoce zvrsti: {ni_plavajoc}")

        if sim.stoich_ok:
            brez_razgradnje = [o for o in task.outputs
                               if o in plavajoce and o not in set(sim.consumed)]
            checks["izhodi_imajo_razgradnjo"] = not brez_razgradnje
            if brez_razgradnje:
                errors.append(f"izhodi nimajo reakcije razgradnje: {brez_razgradnje} "
                              "(opis naloge jo izrecno zahteva)")

        plavajoci_vhodi = [n for n in task.inputs if n in plavajoce]
        checks["vhodi_niso_plavajoci"] = not plavajoci_vhodi
        if plavajoci_vhodi:
            warnings.append(f"vhodi so plavajoce zvrsti, ogrodje jih je pripelo: {plavajoci_vhodi}")

        # ---------- C. smiselnost parametrov ----------
        pv = sim.parameter_values or {}
        negativni = [k for k, v in pv.items() if v < 0]
        checks["parametri_nenegativni"] = not negativni
        if negativni:
            warnings.append(f"negativni parametri: {negativni[:6]}")

        hill = [k for k, v in pv.items() if k.lower().lstrip("_") in HILL_IMENA and not 1.0 <= v <= 6.0]
        checks["hillov_koeficient"] = not hill
        if hill:
            warnings.append(f"Hillov koeficient zunaj obmocja 1-6: {hill}")

        ekstremni = [k for k, v in pv.items() if v != 0 and not 1e-6 <= abs(v) <= 1e6]
        checks["velikostni_razredi"] = not ekstremni
        if ekstremni:
            warnings.append(f"parametri z ekstremnimi velikostnimi razredi: {ekstremni[:6]}")

        n_reakcij = len(sim.model_info.get("reactions", []))
        checks["netrivialna_zgradba"] = n_reakcij >= 2 * len(task.outputs)
        if not checks["netrivialna_zgradba"]:
            warnings.append(f"model ima samo {n_reakcij} reakcij za {len(task.outputs)} izhodov")

    return rep