# ThaiAEC-Bench Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the ThaiAEC-Bench pipeline — a new repo that runs the AECV-Bench object-counting and QA benchmarks against Thai construction drawings, bilingual (TH/EN), with a bilingual LLM judge, annotation app, and language-gap reporting.

**Architecture:** New repo `thai-aec-bench` with our own package `thai_bench/` (schema, adapters, judge, reports) and a `vendored/` copy of AECV-Bench code (analyzers/parsers/runners) taken verbatim from commit `1c88ec2` of `apipoj/AECV-Bench`. Our dataset format (one JSON per drawing, bilingual QA) is converted by one-way adapters into the exact folder/JSON layouts the vendored runners already understand, so runner + heatmap code needs no changes. Note: the design doc sketched `src/vendored/`; we use top-level `vendored/` + `thai_bench/` instead because vendored modules import themselves as `src.*` — putting them under our own `src/` would collide.

**Tech Stack:** Python ≥ 3.11, pydantic v2, pytest, Pillow (test fixtures), Flask (annotation app), pandas, requests.

## Global Constraints

- New repo path: `/Users/apipoj/Code/thai-aec-bench` (created in Task 1); all file paths below are relative to it.
- Vendored source: `/Users/apipoj/Code/AECV-Bench` at commit `1c88ec2` — never edit files under `vendored/`; any exception must be recorded in `VENDORED.md`.
- `image_id` pattern: `^TH-\d{4}$` (e.g. `TH-0001`); annotation filename must equal `<image_id>.json`, image must be `<image_id>.png`.
- `counting_labels` keys exactly: `Door`, `Window`, `Space`, `Bedroom`, `Toilet` (same as upstream, for cross-benchmark comparability).
- `qa_type` enum: `ocr_qa | spatial_qa | counting_qa | comparative_qa`. Upstream label bucket for `comparative_qa` is named `comparison_qa` — adapters must map it.
- All JSON written with `encoding="utf-8"` and `ensure_ascii=False` (Thai text must stay readable).
- Tests never make network calls — API-calling functions take an injectable `call_fn`.
- Judge model id comes from env `JUDGE_MODEL_ID` (no hardcoded judge).
- Commit after every green test cycle; commit messages in English, conventional-commit style.

---

### Task 1: Scaffold repo + vendor upstream code

**Files:**
- Create: `/Users/apipoj/Code/thai-aec-bench/` (git init), `.gitignore`, `requirements.txt`, `pyproject.toml`, `thai_bench/__init__.py`, `thai_bench/vendor.py`, `VENDORED.md`, `tests/test_vendor.py`
- Create (by copy): `vendored/src/**`, `vendored/run_qa_benchmark.py`, `vendored/run_object_counting_benchmark.py`, `vendored/run_qa_llm_judge_evaluation.py`, `vendored/generate_heatmaps.py`

**Interfaces:**
- Produces: `thai_bench.vendor.ensure_vendored() -> None` — after calling it, `import src.analyzers.openrouter` and `from src.analyzers.openrouter import analyze_floorplan` work. Constant `thai_bench.vendor.VENDOR_DIR: Path`.

- [ ] **Step 1: Create repo and scaffold files**

```bash
mkdir -p /Users/apipoj/Code/thai-aec-bench && cd /Users/apipoj/Code/thai-aec-bench
git init
mkdir -p thai_bench tests vendored scripts
```

`.gitignore`:
```
__pycache__/
*.pyc
.env
.venv/
workdir/
results/
.pytest_cache/
```

`requirements.txt`:
```
pydantic>=2.0
pytest>=8.0
Pillow>=10.0
Flask>=3.0
pandas>=2.0
requests>=2.31
python-dotenv>=1.0
```

`pyproject.toml`:
```toml
[project]
name = "thai-aec-bench"
version = "0.1.0"
requires-python = ">=3.11"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`thai_bench/__init__.py`: empty file.

- [ ] **Step 2: Write the failing test**

`tests/test_vendor.py`:
```python
def test_ensure_vendored_makes_upstream_importable():
    from thai_bench.vendor import ensure_vendored, VENDOR_DIR
    ensure_vendored()
    assert (VENDOR_DIR / "src").is_dir()
    from src.analyzers.openrouter import analyze_floorplan  # noqa: F401
    from src.utils.config import get_api_key  # noqa: F401
```

Run: `cd /Users/apipoj/Code/thai-aec-bench && python -m pytest tests/test_vendor.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.vendor`)

- [ ] **Step 3: Copy vendored code and implement vendor.py**

```bash
cd /Users/apipoj/Code/thai-aec-bench
cp -R /Users/apipoj/Code/AECV-Bench/src vendored/src
cp /Users/apipoj/Code/AECV-Bench/run_qa_benchmark.py vendored/
cp /Users/apipoj/Code/AECV-Bench/run_object_counting_benchmark.py vendored/
cp /Users/apipoj/Code/AECV-Bench/run_qa_llm_judge_evaluation.py vendored/
cp /Users/apipoj/Code/AECV-Bench/generate_heatmaps.py vendored/
```

`thai_bench/vendor.py`:
```python
"""Puts the vendored AECV-Bench code on sys.path so `src.*` imports resolve."""
import sys
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendored"


def ensure_vendored() -> None:
    p = str(VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
```

`VENDORED.md`:
```markdown
# Vendored code

Copied verbatim from https://github.com/apipoj/AECV-Bench (fork of AECFoundry/AECV-Bench)
at commit `1c88ec2`.

Contents: `src/`, `run_qa_benchmark.py`, `run_object_counting_benchmark.py`,
`run_qa_llm_judge_evaluation.py`, `generate_heatmaps.py`.

Rule: do not edit files here. If an edit is unavoidable, list the file and the
exact change in this document.

Local modifications: (none)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_vendor.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore: scaffold thai-aec-bench, vendor AECV-Bench @1c88ec2"
```

---

### Task 2: Dataset schema + shared test fixtures

**Files:**
- Create: `thai_bench/schema.py`, `tests/conftest.py`, `tests/test_schema.py`

**Interfaces:**
- Produces:
  - `thai_bench.schema.QAItem` (pydantic): fields `qa_id: str`, `qa_type: Literal["ocr_qa","spatial_qa","counting_qa","comparative_qa"]`, `task: str = ""`, `question_th: str`, `question_en: str`, `ground_truth: str`, `answer_aliases: list[str] = []`, `verified: bool = False`
  - `thai_bench.schema.DrawingMetadata` (pydantic): `building_type: str`, `discipline: Literal["สถ.","วศ.","ไฟฟ้า","สุขาภิบาล"]`, `sheet_type: str`, `scale: str`, `text_language: Literal["th","en","mixed"]`
  - `thai_bench.schema.ThaiAECRecord` (pydantic): `image_id: str` (pattern `^TH-\d{4}$`), `source: Literal["gov_public","partner","synthetic"]`, `license: str`, `metadata: DrawingMetadata`, `counting_labels: dict[str,int] | None = None`, `qa_items: list[QAItem] = []`, `compliance_items: list = []`, `needs_review: bool = False`
  - `thai_bench.schema.COUNTING_KEYS = ["Door","Window","Space","Bedroom","Toilet"]`
  - `thai_bench.schema.load_record(path: Path) -> ThaiAECRecord`
  - `thai_bench.schema.validate_dataset(annotations_dir: Path, images_dir: Path) -> list[str]` (empty list = valid)
  - pytest fixture `dataset_dir` (from conftest): tmp dir containing `annotations/TH-0001.json`, `annotations/TH-0002.json`, `images/TH-0001.png`, `images/TH-0002.png`

- [ ] **Step 1: Write conftest with sample records**

`tests/conftest.py`:
```python
import json
from pathlib import Path

import pytest
from PIL import Image

SAMPLE_RECORDS = [
    {
        "image_id": "TH-0001",
        "source": "gov_public",
        "license": "CC-BY-4.0",
        "metadata": {
            "building_type": "บ้านพักอาศัย",
            "discipline": "สถ.",
            "sheet_type": "แปลนพื้น",
            "scale": "1:100",
            "text_language": "th",
        },
        "counting_labels": {"Door": 5, "Window": 4, "Space": 6, "Bedroom": 2, "Toilet": 1},
        "qa_items": [
            {
                "qa_id": "ocr1",
                "qa_type": "ocr_qa",
                "task": "read_area_text",
                "question_th": "ห้องครัวมีพื้นที่เท่าไร?",
                "question_en": "What is the area of the kitchen?",
                "ground_truth": "15.5 ตร.ม.",
                "answer_aliases": ["15.5", "15.5 sq.m.", "15.5 m²"],
            },
            {
                "qa_id": "cmp1",
                "qa_type": "comparative_qa",
                "task": "bigger_room",
                "question_th": "ห้องนอนใดใหญ่กว่ากัน?",
                "question_en": "Which bedroom is bigger?",
                "ground_truth": "ห้องนอน 1",
                "answer_aliases": ["Bedroom 1", "BR1"],
            },
        ],
        "compliance_items": [],
    },
    {
        "image_id": "TH-0002",
        "source": "synthetic",
        "license": "generated",
        "metadata": {
            "building_type": "อาคารพาณิชย์",
            "discipline": "สถ.",
            "sheet_type": "แปลนพื้น",
            "scale": "1:75",
            "text_language": "mixed",
        },
        "counting_labels": {"Door": 8, "Window": 6, "Space": 9, "Bedroom": 3, "Toilet": 2},
        "qa_items": [
            {
                "qa_id": "sp1",
                "qa_type": "spatial_qa",
                "task": "adjacency",
                "question_th": "ห้องใดอยู่ติดกับบันได?",
                "question_en": "Which room is adjacent to the staircase?",
                "ground_truth": "ห้องน้ำ",
                "answer_aliases": ["Toilet", "Bathroom"],
            }
        ],
        "compliance_items": [],
    },
]


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    ann = tmp_path / "annotations"
    img = tmp_path / "images"
    ann.mkdir()
    img.mkdir()
    for rec in SAMPLE_RECORDS:
        rid = rec["image_id"]
        (ann / f"{rid}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        Image.new("RGB", (400, 300), "white").save(img / f"{rid}.png")
    return tmp_path
```

- [ ] **Step 2: Write the failing tests**

`tests/test_schema.py`:
```python
import json

import pytest
from pydantic import ValidationError

from thai_bench.schema import ThaiAECRecord, load_record, validate_dataset
from tests.conftest import SAMPLE_RECORDS


def test_valid_record_parses():
    rec = ThaiAECRecord.model_validate(SAMPLE_RECORDS[0])
    assert rec.image_id == "TH-0001"
    assert rec.qa_items[0].question_th == "ห้องครัวมีพื้นที่เท่าไร?"
    assert rec.qa_items[0].verified is False


def test_bad_image_id_rejected():
    bad = dict(SAMPLE_RECORDS[0], image_id="0001")
    with pytest.raises(ValidationError):
        ThaiAECRecord.model_validate(bad)


def test_counting_labels_must_have_all_keys():
    bad = dict(SAMPLE_RECORDS[0], counting_labels={"Door": 1})
    with pytest.raises(ValidationError):
        ThaiAECRecord.model_validate(bad)


def test_load_record_and_validate_dataset_ok(dataset_dir):
    rec = load_record(dataset_dir / "annotations" / "TH-0001.json")
    assert rec.counting_labels["Door"] == 5
    errors = validate_dataset(dataset_dir / "annotations", dataset_dir / "images")
    assert errors == []


def test_validate_dataset_reports_missing_image(dataset_dir):
    (dataset_dir / "images" / "TH-0002.png").unlink()
    errors = validate_dataset(dataset_dir / "annotations", dataset_dir / "images")
    assert len(errors) == 1
    assert "TH-0002" in errors[0]
```

Run: `python -m pytest tests/test_schema.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.schema`)

- [ ] **Step 3: Implement schema.py**

`thai_bench/schema.py`:
```python
"""Dataset schema for ThaiAEC-Bench annotation records (1 JSON = 1 drawing sheet)."""
import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

COUNTING_KEYS = ["Door", "Window", "Space", "Bedroom", "Toilet"]


class QAItem(BaseModel):
    qa_id: str
    qa_type: Literal["ocr_qa", "spatial_qa", "counting_qa", "comparative_qa"]
    task: str = ""
    question_th: str
    question_en: str
    ground_truth: str
    answer_aliases: list[str] = Field(default_factory=list)
    verified: bool = False


class DrawingMetadata(BaseModel):
    building_type: str
    discipline: Literal["สถ.", "วศ.", "ไฟฟ้า", "สุขาภิบาล"]
    sheet_type: str
    scale: str
    text_language: Literal["th", "en", "mixed"]


class ThaiAECRecord(BaseModel):
    image_id: str = Field(pattern=r"^TH-\d{4}$")
    source: Literal["gov_public", "partner", "synthetic"]
    license: str
    metadata: DrawingMetadata
    counting_labels: Optional[dict[str, int]] = None
    qa_items: list[QAItem] = Field(default_factory=list)
    compliance_items: list = Field(default_factory=list)
    needs_review: bool = False

    @field_validator("counting_labels")
    @classmethod
    def _all_counting_keys(cls, v):
        if v is not None:
            missing = [k for k in COUNTING_KEYS if k not in v]
            if missing:
                raise ValueError(f"counting_labels missing keys: {missing}")
        return v


def load_record(path: Path) -> ThaiAECRecord:
    return ThaiAECRecord.model_validate_json(
        Path(path).read_text(encoding="utf-8")
    )


def validate_dataset(annotations_dir: Path, images_dir: Path) -> list[str]:
    """Returns a list of human-readable errors; empty list means valid."""
    errors: list[str] = []
    for p in sorted(Path(annotations_dir).glob("*.json")):
        try:
            rec = load_record(p)
        except Exception as e:  # pydantic errors are long; keep filename first
            errors.append(f"{p.name}: {e}")
            continue
        if rec.image_id != p.stem:
            errors.append(f"{p.name}: image_id '{rec.image_id}' != filename stem")
        if not (Path(images_dir) / f"{rec.image_id}.png").exists():
            errors.append(f"{p.name}: missing image {rec.image_id}.png")
    return errors
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_schema.py -v`
Expected: 5 PASS

- [ ] **Step 5: Commit**

```bash
git add thai_bench/schema.py tests/conftest.py tests/test_schema.py
git commit -m "feat: pydantic schema + dataset validator with bilingual QA items"
```

---

### Task 3: Counting adapter (our format → upstream folder layout)

**Files:**
- Create: `thai_bench/adapter.py`, `tests/test_adapter_counting.py`

**Interfaces:**
- Consumes: `load_record` from Task 2.
- Produces: `thai_bench.adapter.build_counting_dataset(annotations_dir: Path, images_dir: Path, out_dir: Path) -> int` — for every record with `counting_labels`, creates `out_dir/<image_id>/<image_id>.png` + `out_dir/<image_id>/metadata.json` (flat dict `{"Door": int, ...}` exactly like upstream `data/Use Case 1 .../0000-0001/metadata.json`). Returns number of folders written. Also `QA_TYPE_TO_UPSTREAM: dict[str, str]` used by Task 4.

- [ ] **Step 1: Write the failing test**

`tests/test_adapter_counting.py`:
```python
import json

from thai_bench.adapter import build_counting_dataset


def test_build_counting_dataset_layout(dataset_dir):
    out = dataset_dir / "workdir_counting"
    n = build_counting_dataset(
        dataset_dir / "annotations", dataset_dir / "images", out
    )
    assert n == 2
    folder = out / "TH-0001"
    assert (folder / "TH-0001.png").exists()
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert meta == {"Door": 5, "Window": 4, "Space": 6, "Bedroom": 2, "Toilet": 1}


def test_build_counting_dataset_is_idempotent(dataset_dir):
    out = dataset_dir / "workdir_counting"
    build_counting_dataset(dataset_dir / "annotations", dataset_dir / "images", out)
    n = build_counting_dataset(dataset_dir / "annotations", dataset_dir / "images", out)
    assert n == 2
```

Run: `python -m pytest tests/test_adapter_counting.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.adapter`)

- [ ] **Step 2: Implement build_counting_dataset**

`thai_bench/adapter.py`:
```python
"""One-way adapters: ThaiAEC-Bench annotations -> upstream AECV-Bench layouts."""
import json
import shutil
from pathlib import Path

from thai_bench.schema import load_record

# Our qa_type -> key name upstream run_qa_benchmark.py reads from label JSON.
QA_TYPE_TO_UPSTREAM = {
    "ocr_qa": "ocr_qa",
    "spatial_qa": "spatial_qa",
    "counting_qa": "counting_qa",
    "comparative_qa": "comparison_qa",
}


def build_counting_dataset(annotations_dir: Path, images_dir: Path, out_dir: Path) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for p in sorted(Path(annotations_dir).glob("*.json")):
        rec = load_record(p)
        if rec.counting_labels is None:
            continue
        folder = out_dir / rec.image_id
        folder.mkdir(exist_ok=True)
        shutil.copyfile(
            Path(images_dir) / f"{rec.image_id}.png",
            folder / f"{rec.image_id}.png",
        )
        (folder / "metadata.json").write_text(
            json.dumps(rec.counting_labels, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        written += 1
    return written
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_adapter_counting.py -v`
Expected: 2 PASS

- [ ] **Step 4: Commit**

```bash
git add thai_bench/adapter.py tests/test_adapter_counting.py
git commit -m "feat: counting adapter to upstream folder layout"
```

---

### Task 4: QA adapter (bilingual → upstream labels layout)

**Files:**
- Modify: `thai_bench/adapter.py` (append function)
- Create: `tests/test_adapter_qa.py`

**Interfaces:**
- Consumes: `load_record`, `QA_TYPE_TO_UPSTREAM` (Task 3).
- Produces: `thai_bench.adapter.build_qa_dataset(annotations_dir: Path, images_dir: Path, out_dir: Path, language: str) -> int` — `language` is `"th"` or `"en"`; creates `out_dir/images/<image_id>.png` and `out_dir/labels/<image_id>.json` in the exact shape upstream `process_qa_benchmark` reads: `{"image_id", "image_path", "object_counts", "<bucket>": [{"id", "task", "question", "answer", "answer_aliases"}]}`. Question text picked per `language`. Returns number of label files written (records with ≥1 qa_item).

- [ ] **Step 1: Write the failing test**

`tests/test_adapter_qa.py`:
```python
import json

import pytest

from thai_bench.adapter import build_qa_dataset


def test_build_qa_dataset_th(dataset_dir):
    out = dataset_dir / "workdir_qa_th"
    n = build_qa_dataset(
        dataset_dir / "annotations", dataset_dir / "images", out, language="th"
    )
    assert n == 2
    label = json.loads(
        (out / "labels" / "TH-0001.json").read_text(encoding="utf-8")
    )
    assert label["image_id"] == "TH-0001"
    assert label["image_path"] == "images/TH-0001.png"
    assert (out / "images" / "TH-0001.png").exists()
    ocr = label["ocr_qa"][0]
    assert ocr["question"] == "ห้องครัวมีพื้นที่เท่าไร?"
    assert ocr["answer"] == "15.5 ตร.ม."
    assert ocr["answer_aliases"] == ["15.5", "15.5 sq.m.", "15.5 m²"]
    # comparative_qa maps to upstream bucket name comparison_qa
    assert label["comparison_qa"][0]["id"] == "cmp1"
    assert "comparative_qa" not in label


def test_build_qa_dataset_en_picks_english(dataset_dir):
    out = dataset_dir / "workdir_qa_en"
    build_qa_dataset(
        dataset_dir / "annotations", dataset_dir / "images", out, language="en"
    )
    label = json.loads(
        (out / "labels" / "TH-0001.json").read_text(encoding="utf-8")
    )
    assert label["ocr_qa"][0]["question"] == "What is the area of the kitchen?"


def test_build_qa_dataset_rejects_bad_language(dataset_dir):
    with pytest.raises(ValueError):
        build_qa_dataset(
            dataset_dir / "annotations",
            dataset_dir / "images",
            dataset_dir / "x",
            language="fr",
        )
```

Run: `python -m pytest tests/test_adapter_qa.py -v`
Expected: FAIL (`ImportError: build_qa_dataset`)

- [ ] **Step 2: Implement build_qa_dataset (append to thai_bench/adapter.py)**

```python
def build_qa_dataset(
    annotations_dir: Path, images_dir: Path, out_dir: Path, language: str
) -> int:
    if language not in ("th", "en"):
        raise ValueError(f"language must be 'th' or 'en', got {language!r}")
    images_out = Path(out_dir) / "images"
    labels_out = Path(out_dir) / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    written = 0
    for p in sorted(Path(annotations_dir).glob("*.json")):
        rec = load_record(p)
        if not rec.qa_items:
            continue
        label: dict = {
            "image_id": rec.image_id,
            "image_path": f"images/{rec.image_id}.png",
            "object_counts": rec.counting_labels or {},
        }
        for qa in rec.qa_items:
            bucket = QA_TYPE_TO_UPSTREAM[qa.qa_type]
            question = qa.question_th if language == "th" else qa.question_en
            label.setdefault(bucket, []).append(
                {
                    "id": qa.qa_id,
                    "task": qa.task,
                    "question": question,
                    "answer": qa.ground_truth,
                    "answer_aliases": qa.answer_aliases,
                }
            )
        shutil.copyfile(
            Path(images_dir) / f"{rec.image_id}.png",
            images_out / f"{rec.image_id}.png",
        )
        (labels_out / f"{rec.image_id}.json").write_text(
            json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        written += 1
    return written
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_adapter_qa.py -v`
Expected: 3 PASS

- [ ] **Step 4: Commit**

```bash
git add thai_bench/adapter.py tests/test_adapter_qa.py
git commit -m "feat: bilingual QA adapter to upstream labels layout"
```

---

### Task 5: Bilingual LLM judge

**Files:**
- Create: `thai_bench/judge.py`, `tests/test_judge.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (reads upstream result CSV: columns `image_id,qa_id,qa_type,task,question,ground_truth,model_answer`).
- Produces:
  - `thai_bench.judge.build_judge_prompt(question: str, ground_truth: str, aliases: list[str], model_answer: str) -> str`
  - `thai_bench.judge.parse_judge_response(text: str) -> dict` — returns `{"score": 0|1, "reasoning": str}`; tolerant of surrounding prose/markdown fences; raises `ValueError` if no JSON object with a `score` key found.
  - `thai_bench.judge.load_alias_index(annotations_dir: Path) -> dict[tuple[str, str], list[str]]` — `(image_id, qa_id) -> answer_aliases`.
  - `thai_bench.judge.judge_csv(results_csv: Path, annotations_dir: Path, out_csv: Path, call_fn) -> int` — judges every row, writes input columns + `score,reasoning`, returns row count. `call_fn(prompt: str) -> str` is injected; production impl is `openrouter_call`.
  - `thai_bench.judge.openrouter_call(prompt: str) -> str` — POSTs to OpenRouter chat completions with model `os.environ["JUDGE_MODEL_ID"]` and key `OPEN_ROUTER_API_KEY`, temperature 0.

- [ ] **Step 1: Write the failing tests**

`tests/test_judge.py`:
```python
import csv
import json

import pytest

from thai_bench.judge import (
    build_judge_prompt,
    judge_csv,
    load_alias_index,
    parse_judge_response,
)

RESULT_ROW = {
    "image_id": "TH-0001",
    "qa_id": "ocr1",
    "qa_type": "ocr_qa",
    "task": "read_area_text",
    "question": "ห้องครัวมีพื้นที่เท่าไร?",
    "ground_truth": "15.5 ตร.ม.",
    "model_answer": "The kitchen is 15.5 m².",
}


def test_prompt_contains_all_grading_material():
    p = build_judge_prompt(
        RESULT_ROW["question"],
        RESULT_ROW["ground_truth"],
        ["15.5", "15.5 m²"],
        RESULT_ROW["model_answer"],
    )
    assert "ห้องครัวมีพื้นที่เท่าไร?" in p
    assert "15.5 ตร.ม." in p
    assert "15.5 m²" in p
    assert "The kitchen is 15.5 m²." in p
    assert "Thai or English" in p  # bilingual instruction present


def test_parse_judge_response_tolerates_fences():
    text = 'Sure.\n```json\n{"score": 1, "reasoning": "matches alias"}\n```'
    assert parse_judge_response(text) == {"score": 1, "reasoning": "matches alias"}


def test_parse_judge_response_rejects_garbage():
    with pytest.raises(ValueError):
        parse_judge_response("I cannot grade this.")


def test_load_alias_index(dataset_dir):
    idx = load_alias_index(dataset_dir / "annotations")
    assert idx[("TH-0001", "ocr1")] == ["15.5", "15.5 sq.m.", "15.5 m²"]


def test_judge_csv_end_to_end(dataset_dir, tmp_path):
    results = tmp_path / "qa_results_modelx.csv"
    with results.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(RESULT_ROW.keys()))
        w.writeheader()
        w.writerow(RESULT_ROW)

    def fake_call(prompt: str) -> str:
        assert "15.5 m²" in prompt  # alias made it into the prompt
        return '{"score": 1, "reasoning": "semantically equal"}'

    out = tmp_path / "qa_results_modelx_judged.csv"
    n = judge_csv(results, dataset_dir / "annotations", out, call_fn=fake_call)
    assert n == 1
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert rows[0]["score"] == "1"
    assert rows[0]["reasoning"] == "semantically equal"
```

Run: `python -m pytest tests/test_judge.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.judge`)

- [ ] **Step 2: Implement judge.py**

`thai_bench/judge.py`:
```python
"""Bilingual LLM-as-judge for ThaiAEC-Bench QA results."""
import csv
import json
import os
import re
from pathlib import Path

import requests

from thai_bench.schema import load_record

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT_TEMPLATE = """You are grading an AI model's answer about a Thai construction drawing.

Question: {question}
Ground-truth answer: {ground_truth}
Also-acceptable aliases:
{alias_block}

Model's answer: {model_answer}

The answer may be in Thai or English — grade by MEANING, not wording.
Treat translated units as equal (e.g. "ตร.ม." == "m²" == "sq.m.",
"ห้องน้ำ" == "toilet"/"bathroom"). Numeric values must match the ground
truth or an alias exactly after unit normalization.

Reply with ONLY this JSON object, nothing else:
{{"score": 0 or 1, "reasoning": "<one short sentence>"}}"""


def build_judge_prompt(
    question: str, ground_truth: str, aliases: list[str], model_answer: str
) -> str:
    alias_block = "\n".join(f"- {a}" for a in aliases) if aliases else "- (none)"
    return PROMPT_TEMPLATE.format(
        question=question,
        ground_truth=ground_truth,
        alias_block=alias_block,
        model_answer=model_answer,
    )


def parse_judge_response(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in judge response: {text[:200]!r}")
    data = json.loads(match.group(0))
    if "score" not in data or data["score"] not in (0, 1):
        raise ValueError(f"judge response missing binary score: {data!r}")
    return {"score": data["score"], "reasoning": str(data.get("reasoning", ""))}


def load_alias_index(annotations_dir: Path) -> dict[tuple[str, str], list[str]]:
    index: dict[tuple[str, str], list[str]] = {}
    for p in sorted(Path(annotations_dir).glob("*.json")):
        rec = load_record(p)
        for qa in rec.qa_items:
            index[(rec.image_id, qa.qa_id)] = qa.answer_aliases
    return index


def openrouter_call(prompt: str) -> str:
    payload = {
        "model": os.environ["JUDGE_MODEL_ID"],
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {"Authorization": f"Bearer {os.environ['OPEN_ROUTER_API_KEY']}"}
    resp = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def judge_csv(
    results_csv: Path, annotations_dir: Path, out_csv: Path, call_fn=openrouter_call
) -> int:
    aliases = load_alias_index(annotations_dir)
    with Path(results_csv).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out_rows = []
    for row in rows:
        prompt = build_judge_prompt(
            row["question"],
            row["ground_truth"],
            aliases.get((row["image_id"], row["qa_id"]), []),
            row["model_answer"],
        )
        verdict = parse_judge_response(call_fn(prompt))
        out_rows.append({**row, "score": verdict["score"], "reasoning": verdict["reasoning"]})
    fieldnames = list(rows[0].keys()) + ["score", "reasoning"] if rows else []
    with Path(out_csv).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return len(out_rows)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_judge.py -v`
Expected: 5 PASS

- [ ] **Step 4: Commit**

```bash
git add thai_bench/judge.py tests/test_judge.py
git commit -m "feat: bilingual LLM judge with alias-aware prompts"
```

---

### Task 6: CLI wrappers `run_counting.py` / `run_qa.py`

**Files:**
- Create: `run_counting.py`, `run_qa.py`, `thai_bench/models_config.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `validate_dataset` (Task 2), `build_counting_dataset` / `build_qa_dataset` (Tasks 3–4), `ensure_vendored` (Task 1), vendored `analyze_floorplan(image_path, model_name, json_schema, open_router_api_key, url, temperature)`.
- Produces:
  - `thai_bench.models_config.MODELS: list[dict]` — entries `{"name": str, "model_id": str, "enabled": bool}`.
  - `run_counting.main(argv: list[str] | None = None) -> int` — args `--annotations --images --workdir --out results/counting [--dry-run]`. Dry run: validate + adapt only. Live: for each folder, call vendored `analyze_floorplan` with `COUNTING_SCHEMA`, write per-model CSV `name,original,extracted` (upstream format, so vendored `generate_heatmaps.py` works on it).
  - `run_qa.main(argv=None) -> int` — args `--annotations --images --workdir --out benchmark_result_qa_{language} --language th|en [--dry-run]`. Live: `ensure_vendored()`, set `os.environ.setdefault("COHERE_API_KEY", "unused")` and `os.environ.setdefault("REPLICATE_API_TOKEN", "unused")` (vendored module requires them at import), import `run_qa_benchmark` and call `process_qa_benchmark(labels_dir, images_dir, output_csv, model_name, open_router_api_key, url, temperature)` per enabled model.
  - `COUNTING_SCHEMA: dict` in `run_counting.py` — JSON schema requiring integer properties `Door, Window, Space, Bedroom, Toilet`.

- [ ] **Step 1: Write the failing tests (dry-run only — no network)**

`tests/test_cli.py`:
```python
import run_counting
import run_qa


def test_run_counting_dry_run(dataset_dir, capsys):
    rc = run_counting.main(
        [
            "--annotations", str(dataset_dir / "annotations"),
            "--images", str(dataset_dir / "images"),
            "--workdir", str(dataset_dir / "workdir_counting"),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (dataset_dir / "workdir_counting" / "TH-0001" / "metadata.json").exists()
    assert "2 folders" in capsys.readouterr().out


def test_run_qa_dry_run_th(dataset_dir, capsys):
    rc = run_qa.main(
        [
            "--annotations", str(dataset_dir / "annotations"),
            "--images", str(dataset_dir / "images"),
            "--workdir", str(dataset_dir / "workdir_qa"),
            "--language", "th",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (dataset_dir / "workdir_qa" / "th" / "labels" / "TH-0001.json").exists()


def test_run_counting_fails_on_invalid_dataset(dataset_dir):
    (dataset_dir / "images" / "TH-0001.png").unlink()
    rc = run_counting.main(
        [
            "--annotations", str(dataset_dir / "annotations"),
            "--images", str(dataset_dir / "images"),
            "--workdir", str(dataset_dir / "w"),
            "--dry-run",
        ]
    )
    assert rc == 1
```

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL (`ModuleNotFoundError: run_counting`)

- [ ] **Step 2: Implement models_config.py and the two wrappers**

`thai_bench/models_config.py`:
```python
"""Single place to choose which models a benchmark run hits."""
MODELS = [
    {"name": "Gemini 3.1 Pro", "model_id": "google/gemini-3.1-pro-preview", "enabled": True},
    {"name": "Claude Opus 4.6", "model_id": "anthropic/claude-opus-4.6", "enabled": True},
    {"name": "GPT-5.4", "model_id": "openai/gpt-5.4", "enabled": True},
    {"name": "Qwen 3.5 Plus", "model_id": "qwen/qwen3.5-plus-02-15", "enabled": False},
]
```

`run_counting.py`:
```python
"""Object-counting benchmark on ThaiAEC-Bench data via vendored analyzers."""
import argparse
import csv
import json
import sys
from pathlib import Path

from thai_bench.adapter import build_counting_dataset
from thai_bench.models_config import MODELS
from thai_bench.schema import validate_dataset
from thai_bench.vendor import ensure_vendored

COUNTING_SCHEMA = {
    "name": "object_counts",
    "schema": {
        "type": "object",
        "properties": {k: {"type": "integer"} for k in
                       ["Door", "Window", "Space", "Bedroom", "Toilet"]},
        "required": ["Door", "Window", "Space", "Bedroom", "Toilet"],
        "additionalProperties": False,
    },
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", default="results/counting")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    errors = validate_dataset(Path(args.annotations), Path(args.images))
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    n = build_counting_dataset(Path(args.annotations), Path(args.images), Path(args.workdir))
    print(f"prepared {n} folders in {args.workdir}")
    if args.dry_run:
        return 0

    ensure_vendored()
    from src.analyzers.openrouter import analyze_floorplan
    from src.utils.config import require_api_key

    api_key = require_api_key("OPEN_ROUTER_API_KEY", "OpenRouter")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in [m for m in MODELS if m["enabled"]]:
        rows = []
        for folder in sorted(Path(args.workdir).iterdir()):
            if not folder.is_dir():
                continue
            original = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            extracted = analyze_floorplan(
                image_path=str(folder / f"{folder.name}.png"),
                model_name=model["model_id"],
                json_schema=COUNTING_SCHEMA,
                open_router_api_key=api_key,
            )
            if isinstance(extracted, str):
                extracted = json.loads(extracted)
            rows.append({
                "name": folder.name,
                "original": json.dumps(original, ensure_ascii=False),
                "extracted": json.dumps(extracted, ensure_ascii=False),
            })
            print(f"{model['name']} {folder.name} done")
        slug = model["model_id"].replace("/", "_").replace("-", "_").replace(".", "")
        out_csv = out_dir / f"{slug}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "original", "extracted"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

`run_qa.py`:
```python
"""QA benchmark on ThaiAEC-Bench data via vendored process_qa_benchmark."""
import argparse
import os
import sys
from pathlib import Path

from thai_bench.adapter import build_qa_dataset
from thai_bench.models_config import MODELS
from thai_bench.schema import validate_dataset
from thai_bench.vendor import ensure_vendored


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--language", choices=["th", "en"], required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    errors = validate_dataset(Path(args.annotations), Path(args.images))
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    lang_dir = Path(args.workdir) / args.language
    n = build_qa_dataset(
        Path(args.annotations), Path(args.images), lang_dir, language=args.language
    )
    print(f"prepared {n} label files in {lang_dir}")
    if args.dry_run:
        return 0

    # Vendored module demands these at import time even when unused.
    os.environ.setdefault("COHERE_API_KEY", "unused")
    os.environ.setdefault("REPLICATE_API_TOKEN", "unused")
    ensure_vendored()
    import run_qa_benchmark as upstream  # vendored

    out_dir = Path(args.out or f"benchmark_result_qa_{args.language}")
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ["OPEN_ROUTER_API_KEY"]
    for model in [m for m in MODELS if m["enabled"]]:
        slug = model["model_id"].replace("/", "_").replace("-", "_").replace(".", "")
        upstream.process_qa_benchmark(
            labels_dir=str(lang_dir / "labels"),
            images_dir=str(lang_dir / "images"),
            output_csv=str(out_dir / f"qa_results_{slug}.csv"),
            model_name=model["model_id"],
            open_router_api_key=api_key,
            url="https://openrouter.ai/api/v1/chat/completions",
            temperature=0.0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_cli.py -v`
Expected: 3 PASS

- [ ] **Step 4: Commit**

```bash
git add run_counting.py run_qa.py thai_bench/models_config.py tests/test_cli.py
git commit -m "feat: CLI wrappers for counting and bilingual QA runs"
```

---

### Task 7: Thai Language Gap report

**Files:**
- Create: `thai_bench/report.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: judged CSVs from Task 5 (`*_judged.csv`, must contain a `score` column; model name = filename stem minus `_judged`).
- Produces:
  - `thai_bench.report.compute_language_gap(judged_dir_th: Path, judged_dir_en: Path) -> list[dict]` — one dict per model present in BOTH dirs: `{"model": str, "score_th": float, "score_en": float, "gap": float}` where `gap = score_en - score_th`, sorted by `score_en` descending.
  - `thai_bench.report.write_gap_report(rows: list[dict], out_csv: Path) -> None`.

- [ ] **Step 1: Write the failing test**

`tests/test_report.py`:
```python
import csv
from pathlib import Path

from thai_bench.report import compute_language_gap, write_gap_report


def _write_judged(path: Path, scores: list[int]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "qa_id", "score"])
        w.writeheader()
        for i, s in enumerate(scores):
            w.writerow({"image_id": f"TH-{i:04d}", "qa_id": "q1", "score": s})


def test_compute_language_gap(tmp_path):
    th = tmp_path / "th"
    en = tmp_path / "en"
    th.mkdir()
    en.mkdir()
    _write_judged(th / "qa_results_modelA_judged.csv", [1, 0, 0, 0])   # 0.25
    _write_judged(en / "qa_results_modelA_judged.csv", [1, 1, 1, 0])   # 0.75
    _write_judged(th / "qa_results_modelB_judged.csv", [1, 1, 1, 1])   # 1.0
    _write_judged(en / "qa_results_modelB_judged.csv", [1, 1, 1, 1])   # 1.0
    _write_judged(th / "qa_results_only_th_judged.csv", [1])           # no EN pair

    rows = compute_language_gap(th, en)
    assert [r["model"] for r in rows] == ["qa_results_modelB", "qa_results_modelA"]
    a = rows[1]
    assert a["score_th"] == 0.25 and a["score_en"] == 0.75 and a["gap"] == 0.5

    out = tmp_path / "gap.csv"
    write_gap_report(rows, out)
    read = list(csv.DictReader(out.open(encoding="utf-8")))
    assert read[0]["model"] == "qa_results_modelB"
```

Run: `python -m pytest tests/test_report.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.report`)

- [ ] **Step 2: Implement report.py**

`thai_bench/report.py`:
```python
"""Thai Language Gap report: EN score minus TH score per model."""
import csv
from pathlib import Path


def _mean_score(csv_path: Path) -> float:
    with csv_path.open(encoding="utf-8") as f:
        scores = [int(row["score"]) for row in csv.DictReader(f)]
    return sum(scores) / len(scores) if scores else 0.0


def compute_language_gap(judged_dir_th: Path, judged_dir_en: Path) -> list[dict]:
    rows = []
    for f_th in sorted(Path(judged_dir_th).glob("*_judged.csv")):
        f_en = Path(judged_dir_en) / f_th.name
        if not f_en.exists():
            continue
        score_th = _mean_score(f_th)
        score_en = _mean_score(f_en)
        rows.append(
            {
                "model": f_th.stem.removesuffix("_judged"),
                "score_th": round(score_th, 4),
                "score_en": round(score_en, 4),
                "gap": round(score_en - score_th, 4),
            }
        )
    return sorted(rows, key=lambda r: -r["score_en"])


def write_gap_report(rows: list[dict], out_csv: Path) -> None:
    with Path(out_csv).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "score_th", "score_en", "gap"])
        writer.writeheader()
        writer.writerows(rows)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_report.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add thai_bench/report.py tests/test_report.py
git commit -m "feat: Thai Language Gap report"
```

---

### Task 8: AI pre-annotation with consensus

**Files:**
- Create: `thai_bench/preannotate.py`, `scripts/preannotate.py`, `tests/test_preannotate.py`

**Interfaces:**
- Consumes: vendored `analyze_floorplan` (live mode only), `COUNTING_KEYS` (Task 2).
- Produces:
  - `thai_bench.preannotate.consensus(drafts: list[dict]) -> tuple[dict | None, bool]` — majority vote over draft dicts (≥2 identical of 3 → that dict, agreed=True; otherwise first draft, agreed=False; empty list → (None, False)).
  - `thai_bench.preannotate.draft_record(image_id: str, source: str, drafts: list[dict]) -> dict` — a ThaiAECRecord-shaped dict with `counting_labels` from consensus, `needs_review = not agreed`, placeholder metadata (`building_type="UNKNOWN"`, `discipline="สถ."`, `sheet_type="แปลนพื้น"`, `scale="UNKNOWN"`, `text_language="th"`), empty `qa_items`.
  - `scripts/preannotate.py` — CLI: `--images <dir> --out drafts/ --source gov_public` loops images, queries the 3 draft models (Gemini 3.1 Pro, Qwen 3.5 Plus, GPT-5.4 — top-3 from upstream benchmark) via `analyze_floorplan` with `COUNTING_SCHEMA` from Task 6, writes one draft JSON per image using `draft_record`.

- [ ] **Step 1: Write the failing tests**

`tests/test_preannotate.py`:
```python
from thai_bench.preannotate import consensus, draft_record
from thai_bench.schema import ThaiAECRecord

A = {"Door": 5, "Window": 4, "Space": 6, "Bedroom": 2, "Toilet": 1}
B = {"Door": 6, "Window": 4, "Space": 6, "Bedroom": 2, "Toilet": 1}


def test_consensus_majority_wins():
    value, agreed = consensus([A, A, B])
    assert value == A and agreed is True


def test_consensus_all_disagree_flags():
    c = dict(A, Door=9)
    value, agreed = consensus([A, B, c])
    assert value == A and agreed is False


def test_consensus_empty():
    assert consensus([]) == (None, False)


def test_draft_record_is_schema_valid_and_flagged():
    rec_dict = draft_record("TH-0007", "gov_public", [A, B, dict(A, Door=9)])
    rec = ThaiAECRecord.model_validate(rec_dict)
    assert rec.image_id == "TH-0007"
    assert rec.counting_labels == A
    assert rec.needs_review is True
    assert rec.qa_items == []
```

Run: `python -m pytest tests/test_preannotate.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.preannotate`)

- [ ] **Step 2: Implement preannotate.py (library)**

`thai_bench/preannotate.py`:
```python
"""AI pre-annotation: 3 models draft counting labels, humans verify."""
import json
from collections import Counter


def consensus(drafts: list[dict]) -> tuple[dict | None, bool]:
    if not drafts:
        return None, False
    keys = [json.dumps(d, sort_keys=True) for d in drafts]
    top_key, count = Counter(keys).most_common(1)[0]
    if count >= 2:
        return json.loads(top_key), True
    return drafts[0], False


def draft_record(image_id: str, source: str, drafts: list[dict]) -> dict:
    value, agreed = consensus(drafts)
    return {
        "image_id": image_id,
        "source": source,
        "license": "TBD-set-on-review",
        "metadata": {
            "building_type": "UNKNOWN",
            "discipline": "สถ.",
            "sheet_type": "แปลนพื้น",
            "scale": "UNKNOWN",
            "text_language": "th",
        },
        "counting_labels": value,
        "qa_items": [],
        "compliance_items": [],
        "needs_review": not agreed,
    }
```

`scripts/preannotate.py`:
```python
"""Draft counting_labels for every image using 3 frontier models."""
import argparse
import json
from pathlib import Path

from thai_bench.vendor import ensure_vendored
from run_counting import COUNTING_SCHEMA
from thai_bench.preannotate import draft_record

DRAFT_MODELS = [
    "google/gemini-3.1-pro-preview",
    "qwen/qwen3.5-plus-02-15",
    "openai/gpt-5.4",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="drafts")
    ap.add_argument("--source", default="gov_public",
                    choices=["gov_public", "partner", "synthetic"])
    args = ap.parse_args()

    ensure_vendored()
    from src.analyzers.openrouter import analyze_floorplan
    from src.utils.config import require_api_key

    api_key = require_api_key("OPEN_ROUTER_API_KEY", "OpenRouter")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for image in sorted(Path(args.images).glob("*.png")):
        drafts = []
        for model_id in DRAFT_MODELS:
            result = analyze_floorplan(
                image_path=str(image),
                model_name=model_id,
                json_schema=COUNTING_SCHEMA,
                open_router_api_key=api_key,
            )
            drafts.append(json.loads(result) if isinstance(result, str) else result)
        record = draft_record(image.stem, args.source, drafts)
        out_path = out_dir / f"{image.stem}.json"
        out_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        flag = "NEEDS REVIEW" if record["needs_review"] else "consensus"
        print(f"{image.stem}: {flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_preannotate.py -v`
Expected: 4 PASS

- [ ] **Step 4: Commit**

```bash
git add thai_bench/preannotate.py scripts/preannotate.py tests/test_preannotate.py
git commit -m "feat: 3-model pre-annotation with consensus flagging"
```

---

### Task 9: Annotation app (Flask, edit mode)

**Files:**
- Create: `annotation_app/__init__.py` (empty), `annotation_app/app.py`, `tests/test_annotation_app.py`

**Interfaces:**
- Consumes: annotation JSONs (schema from Task 2).
- Produces: `annotation_app.app.create_app(annotations_dir: Path, images_dir: Path) -> Flask` with routes:
  - `GET /api/items` → JSON `[{"image_id", "needs_review", "qa_total", "qa_verified"}]`
  - `GET /images/<image_id>.png` → the drawing image
  - `GET /item/<image_id>` → HTML page: image + per-QA edit form (posts via fetch)
  - `POST /api/item/<image_id>/qa/<qa_id>` with JSON body, any subset of `{"ground_truth": str, "answer_aliases": list[str], "verified": bool}` → updates that QA item in the annotation file on disk, returns updated item JSON; 404 for unknown ids.

- [ ] **Step 1: Write the failing tests**

`tests/test_annotation_app.py`:
```python
import json

import pytest

from annotation_app.app import create_app


@pytest.fixture
def client(dataset_dir):
    app = create_app(dataset_dir / "annotations", dataset_dir / "images")
    app.config["TESTING"] = True
    return app.test_client()


def test_list_items(client):
    resp = client.get("/api/items")
    assert resp.status_code == 200
    items = resp.get_json()
    assert [i["image_id"] for i in items] == ["TH-0001", "TH-0002"]
    assert items[0]["qa_total"] == 2
    assert items[0]["qa_verified"] == 0


def test_image_served(client):
    assert client.get("/images/TH-0001.png").status_code == 200


def test_item_page_renders(client):
    resp = client.get("/item/TH-0001")
    assert resp.status_code == 200
    assert "ห้องครัวมีพื้นที่เท่าไร?" in resp.get_data(as_text=True)


def test_edit_qa_persists(client, dataset_dir):
    resp = client.post(
        "/api/item/TH-0001/qa/ocr1",
        json={"ground_truth": "16.0 ตร.ม.", "verified": True},
    )
    assert resp.status_code == 200
    on_disk = json.loads(
        (dataset_dir / "annotations" / "TH-0001.json").read_text(encoding="utf-8")
    )
    qa = next(q for q in on_disk["qa_items"] if q["qa_id"] == "ocr1")
    assert qa["ground_truth"] == "16.0 ตร.ม."
    assert qa["verified"] is True


def test_edit_unknown_qa_404(client):
    assert client.post("/api/item/TH-0001/qa/nope", json={}).status_code == 404
    assert client.post("/api/item/TH-9999/qa/ocr1", json={}).status_code == 404
```

Run: `python -m pytest tests/test_annotation_app.py -v`
Expected: FAIL (`ModuleNotFoundError: annotation_app`)

- [ ] **Step 2: Implement the app**

`annotation_app/app.py`:
```python
"""Expert-verification app: browse drawings, edit QA ground truth, mark verified."""
import json
from pathlib import Path

from flask import Flask, abort, jsonify, render_template_string, request, send_from_directory

ITEM_PAGE = """<!doctype html>
<title>{{ image_id }} — ThaiAEC-Bench annotation</title>
<h1>{{ image_id }}</h1>
<img src="/images/{{ image_id }}.png" style="max-width:60%;border:1px solid #ccc">
<div>
{% for qa in qa_items %}
  <fieldset id="qa-{{ qa.qa_id }}">
    <legend>{{ qa.qa_id }} ({{ qa.qa_type }})</legend>
    <p>TH: {{ qa.question_th }}<br>EN: {{ qa.question_en }}</p>
    <label>Ground truth
      <input name="ground_truth" value="{{ qa.ground_truth }}" size="40">
    </label>
    <label>Aliases (| separated)
      <input name="aliases" value="{{ qa.answer_aliases | join('|') }}" size="40">
    </label>
    <label><input type="checkbox" name="verified"
      {% if qa.verified %}checked{% endif %}> verified</label>
    <button onclick="save('{{ qa.qa_id }}')">Save</button>
  </fieldset>
{% endfor %}
</div>
<script>
async function save(qaId) {
  const f = document.getElementById('qa-' + qaId);
  const body = {
    ground_truth: f.querySelector('[name=ground_truth]').value,
    answer_aliases: f.querySelector('[name=aliases]').value.split('|').filter(Boolean),
    verified: f.querySelector('[name=verified]').checked,
  };
  const resp = await fetch(`/api/item/{{ image_id }}/qa/${qaId}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  f.style.background = resp.ok ? '#e6ffe6' : '#ffe6e6';
}
</script>"""


def create_app(annotations_dir: Path, images_dir: Path) -> Flask:
    annotations_dir = Path(annotations_dir)
    images_dir = Path(images_dir)
    app = Flask(__name__)

    def _load(image_id: str) -> dict:
        path = annotations_dir / f"{image_id}.json"
        if not path.exists():
            abort(404)
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/api/items")
    def list_items():
        items = []
        for p in sorted(annotations_dir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            qa = rec.get("qa_items", [])
            items.append({
                "image_id": rec["image_id"],
                "needs_review": rec.get("needs_review", False),
                "qa_total": len(qa),
                "qa_verified": sum(1 for q in qa if q.get("verified")),
            })
        return jsonify(items)

    @app.get("/images/<image_id>.png")
    def image(image_id):
        return send_from_directory(images_dir, f"{image_id}.png")

    @app.get("/item/<image_id>")
    def item_page(image_id):
        rec = _load(image_id)
        return render_template_string(
            ITEM_PAGE, image_id=image_id, qa_items=rec.get("qa_items", [])
        )

    @app.post("/api/item/<image_id>/qa/<qa_id>")
    def edit_qa(image_id, qa_id):
        rec = _load(image_id)
        payload = request.get_json(force=True) or {}
        for qa in rec.get("qa_items", []):
            if qa["qa_id"] == qa_id:
                for field in ("ground_truth", "answer_aliases", "verified"):
                    if field in payload:
                        qa[field] = payload[field]
                (annotations_dir / f"{image_id}.json").write_text(
                    json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return jsonify(qa)
        abort(404)

    return app


if __name__ == "__main__":
    import sys

    create_app(Path(sys.argv[1]), Path(sys.argv[2])).run(debug=True, port=5001)
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `python -m pytest tests/test_annotation_app.py -v`
Expected: 5 PASS

- [ ] **Step 4: Commit**

```bash
git add annotation_app/ tests/test_annotation_app.py
git commit -m "feat: Flask annotation app with QA edit + verify mode"
```

---

### Task 10: Hugging Face export builder

**Files:**
- Create: `thai_bench/export_hf.py`, `tests/test_export_hf.py`

**Interfaces:**
- Consumes: `load_record` (Task 2).
- Produces: `thai_bench.export_hf.build_hf_records(annotations_dir: Path, images_dir: Path) -> list[dict]` — one flat dict per drawing: `image` (absolute path str, HF imagefolder convention), `image_id`, `source`, `license`, all four metadata fields flattened (`building_type`, `discipline`, `sheet_type`, `scale`, `text_language`), `counting_labels` (JSON string or None), `qa_items` (JSON string). Actual `push_to_hub` is a manual runbook step, not code.

- [ ] **Step 1: Write the failing test**

`tests/test_export_hf.py`:
```python
import json

from thai_bench.export_hf import build_hf_records


def test_build_hf_records(dataset_dir):
    rows = build_hf_records(dataset_dir / "annotations", dataset_dir / "images")
    assert len(rows) == 2
    row = rows[0]
    assert row["image_id"] == "TH-0001"
    assert row["image"].endswith("TH-0001.png")
    assert row["building_type"] == "บ้านพักอาศัย"
    assert json.loads(row["counting_labels"])["Door"] == 5
    qa = json.loads(row["qa_items"])
    assert qa[0]["question_th"] == "ห้องครัวมีพื้นที่เท่าไร?"
```

Run: `python -m pytest tests/test_export_hf.py -v`
Expected: FAIL (`ModuleNotFoundError: thai_bench.export_hf`)

- [ ] **Step 2: Implement export_hf.py**

`thai_bench/export_hf.py`:
```python
"""Flatten annotation records into rows suitable for datasets.Dataset.from_list."""
import json
from pathlib import Path

from thai_bench.schema import load_record


def build_hf_records(annotations_dir: Path, images_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(Path(annotations_dir).glob("*.json")):
        rec = load_record(p)
        rows.append(
            {
                "image": str((Path(images_dir) / f"{rec.image_id}.png").resolve()),
                "image_id": rec.image_id,
                "source": rec.source,
                "license": rec.license,
                "building_type": rec.metadata.building_type,
                "discipline": rec.metadata.discipline,
                "sheet_type": rec.metadata.sheet_type,
                "scale": rec.metadata.scale,
                "text_language": rec.metadata.text_language,
                "counting_labels": (
                    json.dumps(rec.counting_labels, ensure_ascii=False)
                    if rec.counting_labels
                    else None
                ),
                "qa_items": json.dumps(
                    [qa.model_dump() for qa in rec.qa_items], ensure_ascii=False
                ),
            }
        )
    return rows
```

- [ ] **Step 3: Run test to verify it passes**

Run: `python -m pytest tests/test_export_hf.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add thai_bench/export_hf.py tests/test_export_hf.py
git commit -m "feat: Hugging Face export row builder"
```

---

### Task 11: Leaderboard HTML generator

**Files:**
- Create: `scripts/build_leaderboard.py`, `tests/test_leaderboard.py`

**Interfaces:**
- Consumes: `compute_language_gap` rows (Task 7): `{"model", "score_th", "score_en", "gap"}`.
- Produces: `scripts.build_leaderboard.render_leaderboard(rows: list[dict], title: str) -> str` (full HTML doc, one table row per model) and `main()` CLI: `--th <judged_dir> --en <judged_dir> --out leaderboard.html`.

- [ ] **Step 1: Write the failing test**

`tests/test_leaderboard.py`:
```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from build_leaderboard import render_leaderboard


def test_render_leaderboard_table():
    rows = [
        {"model": "modelB", "score_th": 1.0, "score_en": 1.0, "gap": 0.0},
        {"model": "modelA", "score_th": 0.25, "score_en": 0.75, "gap": 0.5},
    ]
    html = render_leaderboard(rows, title="ThaiAEC-Bench Leaderboard")
    assert "<title>ThaiAEC-Bench Leaderboard</title>" in html
    assert html.index("modelB") < html.index("modelA")  # keeps given order
    assert "0.2500" in html and "0.5000" in html
```

Run: `python -m pytest tests/test_leaderboard.py -v`
Expected: FAIL (`ModuleNotFoundError: build_leaderboard`)

- [ ] **Step 2: Implement build_leaderboard.py**

`scripts/build_leaderboard.py`:
```python
"""Static leaderboard HTML from Thai Language Gap rows."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from thai_bench.report import compute_language_gap  # noqa: E402

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
tr:nth-child(even) {{ background: #f7f7f7; }}
</style></head><body>
<h1>{title}</h1>
<table>
<tr><th>Model</th><th>Score (TH)</th><th>Score (EN)</th><th>Language Gap</th></tr>
{rows}
</table></body></html>"""

ROW = "<tr><td>{model}</td><td>{score_th:.4f}</td><td>{score_en:.4f}</td><td>{gap:.4f}</td></tr>"


def render_leaderboard(rows: list[dict], title: str) -> str:
    body = "\n".join(ROW.format(**r) for r in rows)
    return PAGE.format(title=title, rows=body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--th", required=True)
    ap.add_argument("--en", required=True)
    ap.add_argument("--out", default="leaderboard.html")
    ap.add_argument("--title", default="ThaiAEC-Bench Leaderboard")
    args = ap.parse_args()
    rows = compute_language_gap(Path(args.th), Path(args.en))
    Path(args.out).write_text(render_leaderboard(rows, args.title), encoding="utf-8")
    print(f"wrote {args.out} ({len(rows)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Run test to verify it passes**

Run: `python -m pytest tests/test_leaderboard.py -v`
Expected: PASS

- [ ] **Step 4: Run the full suite**

Run: `python -m pytest -v`
Expected: all tests PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/build_leaderboard.py tests/test_leaderboard.py
git commit -m "feat: static leaderboard generator"
```

---

### Task 12: README + pilot runbook + publish repo

**Files:**
- Create: `README.md`, `.env.example`, `docs/PILOT_RUNBOOK.md`

**Interfaces:**
- Consumes: everything above (documents it).
- Produces: public repo `apipoj/thai-aec-bench` on GitHub.

- [ ] **Step 1: Write .env.example**

```
OPEN_ROUTER_API_KEY=your_openrouter_key_here
JUDGE_MODEL_ID=google/gemini-3.1-pro-preview
```

- [ ] **Step 2: Write README.md**

Must contain, in this order (write real prose, bilingual TH/EN section headers welcome):
1. What ThaiAEC-Bench is (2-3 sentences; benchmark for VLMs on Thai construction drawings; credits AECV-Bench as upstream with link).
2. Install: `pip install -r requirements.txt`, copy `.env.example` → `.env`.
3. Dataset format: the `annotations/*.json` schema (copy the example record from `tests/conftest.py` `SAMPLE_RECORDS[0]`).
4. Pipeline commands, each one line + one sentence:
   - `python scripts/preannotate.py --images raw_images/ --out drafts/`
   - `python annotation_app/app.py dataset/annotations dataset/images`
   - `python run_counting.py --annotations dataset/annotations --images dataset/images --workdir workdir/counting`
   - `python run_qa.py ... --language th` then `--language en`
   - judging: `python -c` snippet calling `thai_bench.judge.judge_csv` per result CSV (or note: loop in `docs/PILOT_RUNBOOK.md`)
   - `python scripts/build_leaderboard.py --th results/judged_th --en results/judged_en`
5. Metrics: accuracy/MAPE (upstream-compatible), Thai Language Gap definition.
6. License + citation placeholder pointing to the design doc for methodology.

- [ ] **Step 3: Write docs/PILOT_RUNBOOK.md**

Step-by-step for the 10-20 drawing pilot (operational, no code). Pilot input: the 3 DPT (กรมโยธาฯ) drawing sets already collected at `/Users/apipoj/Code/AECV-Bench/refs/dpt/*.drawing.pdf` (~18 A4-landscape pages each; partner drawings deferred to a later phase, so no anonymization needed in this pilot). Flow: render PNG 200 DPI per page (`pdftoppm -png -r 200 in.pdf out_prefix`) → **page selection**: keep แปลนพื้น pages for counting; spec/elevation pages usable for OCR QA only (record in `metadata.sheet_type`) → `scripts/preannotate.py` → rename/number drafts `TH-0001..` → verify in annotation app (expert checklist: counting labels, QA answers; cross-check counts against the matching `*.boq.xls` quantity takeoff) → move verified drafts to `dataset/annotations/` → run both benchmarks both languages → judge → leaderboard. Include the judging loop snippet:

```bash
for f in benchmark_result_qa_th/*.csv; do
  python -c "
from pathlib import Path
from thai_bench.judge import judge_csv
src = Path('$f')
judge_csv(src, Path('dataset/annotations'),
          Path('results/judged_th') / (src.stem + '_judged.csv'))
"
done
```

(and the same for `_en`).

- [ ] **Step 4: Publish**

```bash
git add README.md .env.example docs/PILOT_RUNBOOK.md
git commit -m "docs: README + pilot runbook"
gh repo create apipoj/thai-aec-bench --public --source=. --push
```

Expected: repo visible at https://github.com/apipoj/thai-aec-bench

---

## Self-Review Notes

- **Spec coverage:** schema §2 → Task 2; adapters/architecture §3 → Tasks 1, 3, 4, 6; bilingual judge §3.2(3) → Task 5; Thai Language Gap §5.1 → Tasks 7, 11; pre-annotation workflow §4 → Task 8; annotation app §4(2) → Task 9; HF publishing §5.3 → Task 10 + runbook; leaderboard §5.2 → Task 11. **Deferred beyond this plan (operational, not code):** collecting the full 120 drawings, expert recruitment, Cross-benchmark Delta (needs a completed upstream-format run first — compute manually from `results/` when both exist), HF `push_to_hub` (manual step in runbook), Phase 2 compliance tasks.
- **Layout deviation from design doc:** `vendored/` + `thai_bench/` at top level instead of `src/vendored/` — vendored modules self-import as `src.*`; explained in plan header.
- **Type consistency check:** `QA_TYPE_TO_UPSTREAM` defined Task 3, used Task 4; `COUNTING_SCHEMA` defined Task 6 (`run_counting.py`), imported by Task 8 script; judged-CSV naming `*_judged.csv` produced in runbook/judge examples matches `compute_language_gap` glob; `score` column written by Task 5 `judge_csv`, read by Task 7 `_mean_score`.
