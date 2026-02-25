# RFQ Zip Validator (Simple)

Simple Python pipeline to process RFQ zip files (PDF, image, Excel), extract parts hierarchy up to 3 levels, and write one CSV.

## Python version

This repo is configured for **Python 3.13** (detected on your machine: `3.13.7`).

## Setup

```bash
cd rfq-zip-validator-py
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`.

Prompts:
- `prompts/rfq_parts_prompt.txt` -> extraction/business rules
- `prompts/agent_wrapper_prompt.txt` -> tool protocol wrapper (`ls/cd/readFile/storePart/final`)

## Run

Put your RFQ zip into `input/`, then run:

```bash
python validate-rfq.py your-rfq.zip
```

Optional:

```bash
python validate-rfq.py input/your-rfq.zip --output output/custom.csv --model gemini-2.5-pro --max-files 400
```

`--max-files` is used as the max Gemini agent tool-call count.
Work folder is removed by default after run. Set `KEEP_WORK_DIR=true` to keep debug artifacts.

## Output

- Final CSV: `output/<zip_name>_parts.csv`
- Debug artifacts (`agent_trace.json` + `parts_store.json`) are temporary unless `KEEP_WORK_DIR=true`.

CSV columns:

- `primary_part`
- `secondary_part`
- `third_child_part`
- `drawing_files`
- `standards`
- `missing_parts`
- `notes`
