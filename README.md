# RFQ Zip Validator (Simple)

Simple Python pipeline to process RFQ zip files (PDF, image, Excel), extract parts hierarchy up to 3 levels, and write one Markdown report.
Main agent loop uses Anthropic. File extraction and `readFile` processing use Gemini.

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

Set these keys in `.env`:
- `GEMINI_API_KEY` (PDF/image/excel/text extraction + `readFile`)
- `ANTHROPIC_API_KEY` (main agent tool-decision loop)
- `GEMINI_MAX_OUTPUT_TOKENS` (optional, default `16384`)
- `ANTHROPIC_AGENT_MAX_TOKENS` (optional, default `16000`)
- `ANTHROPIC_AGENT_THINKING_BUDGET` (optional, default `12000`)

Prompts:
- `prompts/rfq_parts_prompt.txt` -> extraction/business rules

## Run

Put your RFQ zip into `input/`, then run:

```bash
python validate-rfq.py your-rfq.zip
```

Optional:

```bash
python validate-rfq.py input/your-rfq.zip --output output/custom.md --model gemini-2.5-pro --agent-model claude-sonnet-4-20250514 --max-files 400
```

`--max-files` is used as the max main-agent tool-call count.
Work folder is removed by default after run. Set `KEEP_WORK_DIR=true` to keep debug artifacts.

## Output

- Final Markdown report: `output/<zip_name>_parts.md`
- Debug artifacts (`agent_trace.json` + `parts_store.json`) are temporary unless `KEEP_WORK_DIR=true`.

Report sections:
- `PACKAGE`
- `PART TREE`
- `FINDINGS`
- `SUMMARY`
