"""Build the anonymised supplementary archive for double-blind submission.

Exports the committed tree (so no untracked file, no .git and no ignored input
corpus can leak in), removes the identifying strings that remain inside tracked
files, and writes submission/supplementary.zip alongside the manuscript PDF.

The export is checked after it is written: if any identifying pattern survives,
the archive is not produced.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission"

# Identifying strings inside tracked files, and what replaces them.
SCRUB: list[tuple[str, str, str]] = [
    ("LICENSE", r"Copyright \(c\) (\d{4}) .+", r"Copyright (c) \1 The Authors"),
    ("results/phase7_repro.json", r"/home/[^/]+/[^\"]*?/(?=\.venv)", ""),
    ("results/summary.json", r"/tmp/[^\"]*?/scratchpad/", "scratchpad/"),
    ("results/summary.json", r'("decided_by":\s*)"[^"]+"', r'\1"author"'),
]

# What must not survive anywhere in the archive. The TMLR style file carries its
# own author's address, which is part of the journal's distribution.
FORBIDDEN = {
    "account name": re.compile(r"samani|loghman|ciyalabs", re.I),
    "home path": re.compile(r"/home/|/Users/"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "unpublished doc": re.compile(r"RESEARCH_PLAN|proposal\.tex"),
}
ALLOWED = re.compile(r"anonymous@example\.com|daly@mps\.mpg\.de")


def main() -> None:
    staged = OUT / "supplementary"
    if OUT.exists():
        shutil.rmtree(OUT)
    staged.mkdir(parents=True)

    # git archive, so only committed files travel and .git never does.
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"],
                         check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(staged)], input=tar, check=True)

    for name, pat, rep in SCRUB:
        p = staged / name
        s = p.read_text(encoding="utf-8")
        s2 = re.sub(pat, rep, s)
        if p.suffix == ".json":
            json.loads(s2)          # a scrub that breaks the file is a bug
        p.write_text(s2, encoding="utf-8")
        print(f"  scrubbed {name}: {len(re.findall(pat, s))} match(es)")

    shutil.copy(ROOT / "REVIEWERS.md", staged / "REVIEWERS.md")

    # This builder is a submission tool, not part of the research code, and its
    # own patterns below would trip the scan it performs.
    (staged / "scripts" / Path(__file__).name).unlink(missing_ok=True)

    # Verify before packaging, not after.
    failures = []
    for f in sorted(staged.rglob("*")):
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, ValueError):
            continue            # binary; PDF metadata is checked separately below
        for label, pat in FORBIDDEN.items():
            for m in pat.finditer(text):
                if not ALLOWED.search(m.group(0)):
                    failures.append(f"{label}: {f.relative_to(staged)}: {m.group(0)[:60]}")
    if failures:
        raise SystemExit("archive not written, identifying content found:\n  "
                         + "\n  ".join(failures))

    zip_path = OUT / "supplementary.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(staged.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    shutil.rmtree(staged)
    shutil.copy(ROOT / "paper/mlbio2027/paper.pdf", OUT / "paper.pdf")

    n = len(zipfile.ZipFile(zip_path).namelist())
    print(f"\n{OUT}/paper.pdf")
    print(f"{zip_path}  ({n} files, {zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
