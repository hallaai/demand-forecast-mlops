"""The page runs its own copy of the simulation in the browser. It must agree with the Python one."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pipeline.scenarios import simulate, verdict

SIM = Path(__file__).resolve().parent.parent / "site" / "sim.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_simulation_matches_python():
    d = np.random.default_rng(5).poisson(12, (60, 12)).astype(float)
    cases = [(s, 12, p, lead, life) for s in (0, 30) for p in (0, 0.5, 1, 1.7) for lead in (1, 3) for life in (None, 1, 4)]
    js = (f"const s=require({json.dumps(str(SIM))});const d={json.dumps(d.tolist())};"
          f"console.log(JSON.stringify({json.dumps(cases)}.map(c=>s.verdict(s.simulate(d,...c),d))))")
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    for case, g in zip(cases, got):
        want = verdict(simulate(d, *case), d)
        for key, w in want.items():
            assert g[key] == (pytest.approx(w, abs=1e-9) if isinstance(w, float) else w), (case, key)
