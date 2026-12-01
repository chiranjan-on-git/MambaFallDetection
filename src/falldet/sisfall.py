"""Conservative SisFall file discovery and parsing.

The adapter preserves raw integer columns. Channel selection and conversion are
explicit configuration, because a nine-column SisFall row contains two
accelerometer devices and one gyroscope; blindly taking six columns is unsafe.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np

FILE_RE = re.compile(r"^(?P<trial>[DF]\d{2})_(?P<subject>S[AE]\d{2})_R(?P<rep>\d+)\.txt$", re.I)

class SisFallFormatError(ValueError): pass

def discover_files(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"SisFall root does not exist: {root}. Download and extract the dataset first; see docs/dataset_card.md.")
    found=[]
    for path in sorted(root.rglob("*.txt")):
        match=FILE_RE.match(path.name)
        if match:
            meta=match.groupdict(); meta["path"]=path; meta["label"]=1 if meta["trial"].upper().startswith("F") else 0
            found.append(meta)
    return found


def read_recording(path, expected_columns=9):
    """Parse SisFall comma-separated integer rows, including trailing semicolons."""
    rows = []
    bad = 0

    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()

            if not s:
                continue

            # SisFall rows may end with a semicolon.
            s = s.rstrip(";").strip()

            parts = [p.strip() for p in s.split(",")]

            try:
                row = [int(p) for p in parts]
            except ValueError:
                bad += 1
                continue

            if len(row) != expected_columns:
                bad += 1
                continue

            rows.append(row)

    if not rows:
        raise SisFallFormatError(
            f"No valid {expected_columns}-column integer rows in {path} "
            f"(malformed rows: {bad})."
        )

    arr = np.asarray(rows, dtype=np.float32)

    if not np.isfinite(arr).all():
        raise SisFallFormatError(f"Non-finite sample values in {path}.")

    return arr, {
        "rows": int(len(arr)),
        "malformed_rows_skipped": bad,
        "columns": int(arr.shape[1]),
    }


def inspect_dataset(root):
    files=discover_files(root)
    if not files: raise SisFallFormatError(f"No files matching Dxx/Fxx participant naming convention found under {root}. Check extraction directory.")
    subjects=sorted({x['subject'] for x in files})
    labels={"fall":0,"non_fall":0}; columns={}; samples=0; errors=[]; malformed=0
    for item in files:
        try:
            arr, info=read_recording(item['path']); samples += len(arr); malformed += info['malformed_rows_skipped']; columns[str(arr.shape[1])]=columns.get(str(arr.shape[1]),0)+1
            labels['fall' if item['label'] else 'non_fall'] += 1
        except Exception as e: errors.append({"file":str(item['path']),"reason":str(e)})
    return {"root":str(Path(root)),"recordings_discovered":len(files),"subjects":subjects,"subject_count":len(subjects),"trial_counts":labels,"column_count_distribution":columns,"valid_sample_rows":samples,"malformed_rows_skipped":malformed,"errors":errors,"file_examples":[str(x['path']) for x in files[:10]],"channel_mapping_status":"Not verified from file values alone; configure explicitly and consult dataset documentation."}
