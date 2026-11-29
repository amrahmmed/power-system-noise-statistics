"""Ensure distributable archives contain the new package, not legacy assets."""
from pathlib import Path
import tarfile
import zipfile

dist = Path("dist")
wheels = list(dist.glob("*.whl"))
sources = list(dist.glob("*.tar.gz"))
assert len(wheels) == len(sources) == 1, "Expected one wheel and one sdist"
excluded = {"Assets.zip", "power_systems_probability_research_competition_final.pdf",
            "power_systems_probability_research_competition_verification.py",
            "power_systems_probability_research_competition.m", "research_day_competition_notes.txt"}
with zipfile.ZipFile(wheels[0]) as z:
    names = z.namelist()
    assert "powernoise/core.py" in names
    assert "powernoise/benchmark.py" in names
    assert any(n.endswith("/licenses/LICENSE") for n in names)
    assert any(n.endswith("/licenses/LICENSE-SCOPE.md") for n in names)
    meta = z.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
    assert "License-Expression: MIT" in meta
    assert not (excluded & {Path(n).name for n in names})
with tarfile.open(sources[0]) as t:
    names = t.getnames()
    assert any(n.endswith("/src/powernoise/core.py") for n in names)
    assert any(n.endswith("/LICENSE-SCOPE.md") for n in names)
    assert not (excluded & {Path(n).name for n in names})
print("Wheel and source distribution contents verified.")
