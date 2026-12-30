"""Archive the study and delete only regenerated Round 18 trajectory caches."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from .summary import read_table
from .verify import CACHE, ROOT, SRC


def archive():
    base = Path(__file__).resolve().parents[3]
    with tarfile.open(SRC / "round18.tar.gz", "w:gz") as tar:
        for p in sorted(Path(__file__).parent.glob("*.py")) + [
            base / "tests/test_round18.py"
        ]:
            tar.add(p, arcname=p.relative_to(base))
    with tarfile.open(SRC / "round18.tar.gz") as tar:
        assert all(
            tar.extractfile(member).read() == (base / member.name).read_bytes()
            for member in tar
        )
    results = SRC / "results.sha256"
    files = [
        p
        for p in sorted(ROOT.rglob("*"))
        if p.is_file() and p != results and CACHE not in p.parents
    ]
    results.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
            for p in files
        )
    )
    print("Verified archive and hashed", len(files), "files")


def clean():
    assert any(r["gate"] == "G1" and r["status"] == "FAIL" for r in read_table("gates"))
    assert len(read_table("case_replay")) > 0
    assert len(list((ROOT / "scores").glob("*.npz"))) == 84
    assert "lead reconstruction OK" in (ROOT / "result_checks.log").read_text()
    assert (ROOT / "第18轮环境记忆更新规则实验报告.md").is_file()
    jobs = json.loads((SRC / "maps" / "jobs.json").read_text())
    paths = [CACHE / ("%d-%d-%d.pt" % tuple(r["job"])) for r in jobs] + [
        CACHE / "smoke.npz"
    ]
    assert len(set(paths)) == 103 and all(
        p.is_file() and not p.is_symlink() for p in paths
    )
    size = sum(p.stat().st_size for p in paths)
    for p in paths:
        p.unlink()
    (SRC / "cleanup.log").write_text(
        "python -m examples.running.round18.finish --clean\n"
        f"Removed 102 generated trajectories and one smoke replay ({size} bytes). Retained scores, models, case traces and manifests.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true")
    if parser.parse_args().clean:
        clean()
    archive()
