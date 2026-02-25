#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openpyxl import load_workbook
from pypdf import PdfReader


PDF_EXTENSIONS = {".pdf"}
EXCEL_EXTENSIONS = {".xlsx", ".xlsm", ".xltx", ".xltm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".xml"}

CSV_COLUMNS = [
    "primary_part",
    "secondary_part",
    "third_child_part",
    "drawing_files",
    "standards",
    "missing_parts",
    "notes",
]


# Small helper to keep runtime progress logs consistent and readable.
def log_step(stage: str, message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] [{stage}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate RFQ zip and generate one CSV with part hierarchy."
    )
    parser.add_argument(
        "zip_file",
        help="Zip filename in input/ (example: sample.zip) or full zip path.",
    )
    parser.add_argument(
        "--output",
        help="Output CSV path. Default: output/<zip_name>_parts.csv",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model override. Default uses GEMINI_MODEL or gemini-2.5-pro.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=400,
        help="Max agent tool calls (default: 400).",
    )
    return parser.parse_args()


def tool_ls(folder: Path) -> list[str]:
    return sorted(
        p.name
        for p in folder.iterdir()
        if not p.name.startswith(".") and p.name != "__MACOSX"
    )


def tool_cd(base: Path, cwd: Path, target: str) -> Path:
    candidate = (cwd / target).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"Path escapes extracted workspace: {target}")
    return candidate


def to_relative(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def should_skip_archive_path(path_obj: Path) -> bool:
    for part in path_obj.parts:
        if part == "__MACOSX":
            return True
        if part == ".DS_Store":
            return True
        if part.startswith("._"):
            return True
    return False


def find_nested_zip_files(root: Path) -> list[Path]:
    zips: list[Path] = []
    for candidate in root.rglob("*.zip"):
        rel = candidate.resolve().relative_to(root.resolve())
        if should_skip_archive_path(rel):
            continue
        zips.append(candidate)
    return zips


def safe_extract(zip_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                continue
            if should_skip_archive_path(member_path):
                continue
            archive.extract(member, destination)


def extract_zip_recursive(zip_path: Path, extracted_root: Path) -> None:
    log_step("ZIP", f"Extracting root zip: {zip_path.name}")
    safe_extract(zip_path, extracted_root)
    queue = find_nested_zip_files(extracted_root)
    processed: set[Path] = set()
    nested_count = 0
    while queue:
        nested_zip = queue.pop()
        if nested_zip in processed:
            continue
        processed.add(nested_zip)
        nested_count += 1
        nested_folder = nested_zip.with_suffix("")
        if nested_folder.exists() and not nested_folder.is_dir():
            log_step(
                "ZIP",
                f"Skipping nested zip due to name collision with file: {nested_zip.name}",
            )
            continue
        nested_folder.mkdir(parents=True, exist_ok=True)
        try:
            log_step("ZIP", f"Extracting nested zip: {nested_zip.name}")
            safe_extract(nested_zip, nested_folder)
            nested_zip.unlink(missing_ok=True)
        except zipfile.BadZipFile:
            log_step("ZIP", f"Skipping bad zip: {nested_zip.name}")
            continue
        queue.extend(p for p in find_nested_zip_files(nested_folder) if p not in processed)
    log_step("ZIP", f"Zip extraction complete. Nested zips processed: {nested_count}")


def walk_files_with_tools(root: Path) -> list[Path]:
    files: list[Path] = []
    stack = [root]
    while stack:
        cwd = stack.pop()
        for name in tool_ls(cwd):
            target = tool_cd(root, cwd, name)
            if target.is_dir():
                stack.append(target)
            elif target.is_file():
                files.append(target)
    return sorted(files)


def clip_text(text: str, max_chars: int = 8000) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact[:max_chars]


def extract_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    chunks: list[str] = []
    for page in reader.pages[:20]:
        page_text = page.extract_text() or ""
        if page_text.strip():
            chunks.append(page_text)
        if sum(len(c) for c in chunks) > 24000:
            break
    return clip_text("\n".join(chunks))


def extract_excel_text(file_path: Path) -> str:
    workbook = load_workbook(filename=str(file_path), data_only=True, read_only=True)
    chunks: list[str] = []
    for sheet in workbook.worksheets:
        chunks.append(f"[Sheet: {sheet.title}]")
        for idx, row in enumerate(sheet.iter_rows(values_only=True), start=1):
            if idx > 120:
                break
            values = [str(v).strip() for v in row if v is not None and str(v).strip()]
            if values:
                chunks.append(" | ".join(values))
    workbook.close()
    return clip_text("\n".join(chunks))


def extract_text_file(file_path: Path) -> str:
    return clip_text(file_path.read_text(encoding="utf-8", errors="ignore"))


def image_mime(ext: str) -> str:
    mapping = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }
    return mapping.get(ext, "image/png")


def extract_image_text(file_path: Path, client: genai.Client, model: str) -> str:
    prompt = (
        "Read this manufacturing drawing image and return only concise plain text clues: "
        "part numbers, subpart numbers, drawing references, standards, and raw material details."
    )
    part = types.Part.from_bytes(
        data=file_path.read_bytes(),
        mime_type=image_mime(file_path.suffix.lower()),
    )
    response = client.models.generate_content(
        model=model,
        contents=[prompt, part],
        config=types.GenerateContentConfig(temperature=0),
    )
    return clip_text(response.text or "")


def extract_part_candidates(text: str, file_name: str) -> list[str]:
    joined = f"{file_name}\n{text}"
    pattern = re.compile(r"\b[A-Z0-9]+(?:[.-][A-Z0-9]+){1,5}\b", re.IGNORECASE)
    found = {m.group(0).strip() for m in pattern.finditer(joined)}
    return sorted(found)[:20]


def tool_check_file(file_path: Path, client: genai.Client, model: str) -> dict[str, Any]:
    ext = file_path.suffix.lower()
    text = ""
    file_kind = "other"
    try:
        if ext in PDF_EXTENSIONS:
            file_kind = "pdf"
            text = extract_pdf_text(file_path)
        elif ext in EXCEL_EXTENSIONS:
            file_kind = "excel"
            text = extract_excel_text(file_path)
        elif ext in IMAGE_EXTENSIONS:
            file_kind = "image"
            text = extract_image_text(file_path, client, model)
        elif ext in TEXT_EXTENSIONS:
            file_kind = "text"
            text = extract_text_file(file_path)
    except Exception as error:
        text = f"Extraction error: {error}"
    return {
        "kind": file_kind,
        "file_name": file_path.name,
        "text": clip_text(text, 2000),
        "part_candidates": extract_part_candidates(text, file_path.name),
    }


def build_manifest(
    extracted_root: Path,
    client: genai.Client,
    model: str,
    max_files: int,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    total_chars = 0
    char_budget = 250000
    supported = (
        PDF_EXTENSIONS | EXCEL_EXTENSIONS | IMAGE_EXTENSIONS | TEXT_EXTENSIONS
    )
    files = walk_files_with_tools(extracted_root)
    log_step("SCAN", f"Discovered {len(files)} total files in extracted workspace")
    for file_path in files:
        if len(manifest) >= max_files:
            log_step("SCAN", f"Reached max file limit: {max_files}")
            break
        if file_path.suffix.lower() not in supported:
            continue
        rel = to_relative(file_path, extracted_root)
        log_step("CHECK", f"Reading file {len(manifest) + 1}: {rel}")
        checked = tool_check_file(file_path, client, model)
        total_chars += len(checked["text"])
        if total_chars > char_budget:
            log_step("SCAN", f"Reached text budget: {char_budget} chars")
            break
        manifest.append(
            {
                "relative_path": rel,
                "file_name": file_path.name,
                "kind": checked["kind"],
                "part_candidates": checked["part_candidates"],
                "text_excerpt": checked["text"],
            }
        )
    log_step("SCAN", f"Manifest build complete. Files analyzed: {len(manifest)}")
    return manifest


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_json_response(text: str) -> dict[str, Any]:
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [v.strip() for v in re.split(r"[,\n;|]", value) if v.strip()]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def normalize_row(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "primary_part": str(raw.get("primary_part", "")).strip(),
        "secondary_part": str(raw.get("secondary_part", "")).strip(),
        "third_child_part": str(raw.get("third_child_part", "")).strip(),
        "drawing_files": normalize_list(raw.get("drawing_files")),
        "standards": normalize_list(raw.get("standards")),
        "missing_parts": normalize_list(raw.get("missing_parts")),
        "notes": str(raw.get("notes", "")).strip(),
    }


def tool_store_part(store: dict[str, dict[str, Any]], row: dict[str, Any]) -> None:
    key = "||".join(
        [
            row["primary_part"].lower(),
            row["secondary_part"].lower(),
            row["third_child_part"].lower(),
        ]
    )
    if key not in store:
        store[key] = {
            "primary_part": row["primary_part"],
            "secondary_part": row["secondary_part"],
            "third_child_part": row["third_child_part"],
            "drawing_files": [],
            "standards": [],
            "missing_parts": [],
            "notes": row["notes"],
        }
    target = store[key]
    for list_field in ["drawing_files", "standards", "missing_parts"]:
        target[list_field] = normalize_list(target[list_field] + row[list_field])
    if row["notes"] and row["notes"] not in target["notes"]:
        target["notes"] = "; ".join(
            x for x in [target["notes"].strip(), row["notes"].strip()] if x
        )


def run_main_prompt(
    client: genai.Client,
    model: str,
    prompt_text: str,
    rfq_zip_name: str,
    manifest: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    payload = {
        "rfq_zip_name": rfq_zip_name,
        "max_hierarchy_depth": 3,
        "files": manifest,
    }
    full_prompt = (
        prompt_text.strip()
        + "\n\nInput JSON:\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )
    response = client.models.generate_content(
        model=model,
        contents=full_prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    log_step("LLM", "Gemini response received for hierarchy extraction")
    parsed = parse_json_response(response.text or "{}")
    rows = parsed.get("rows", [])
    if not isinstance(rows, list):
        return []
    return [normalize_row(r) for r in rows if isinstance(r, dict)]


def write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    log_step("OUTPUT", f"Writing CSV to: {output_csv}")
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "primary_part": row["primary_part"],
                    "secondary_part": row["secondary_part"],
                    "third_child_part": row["third_child_part"],
                    "drawing_files": " | ".join(row["drawing_files"]),
                    "standards": " | ".join(row["standards"]),
                    "missing_parts": " | ".join(row["missing_parts"]),
                    "notes": row["notes"],
                }
            )


def resolve_zip_path(repo_root: Path, zip_arg: str) -> Path:
    candidate = Path(zip_arg)
    if candidate.exists():
        return candidate.resolve()
    input_candidate = repo_root / "input" / zip_arg
    if input_candidate.exists():
        return input_candidate.resolve()
    raise FileNotFoundError(
        f"Zip file not found: {zip_arg}. Put it in {repo_root / 'input'} or use a full path."
    )


def resolve_agent_path(root: Path, cwd: Path, raw_path: str | None) -> Path:
    if not raw_path or raw_path.strip() in {"", "."}:
        target = cwd.resolve()
    else:
        candidate = Path(raw_path.strip())
        target = candidate.resolve() if candidate.is_absolute() else (cwd / candidate).resolve()
    if target != root.resolve() and root.resolve() not in target.parents:
        raise ValueError(f"Path escapes extracted workspace: {raw_path}")
    return target


def list_dir_entries(folder: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name in tool_ls(folder):
        child = folder / name
        if child.name.startswith("._") or child.name == ".DS_Store":
            continue
        rows.append(
            {
                "name": name,
                "type": "dir" if child.is_dir() else "file",
            }
        )
    return rows


def agent_read_file(
    *,
    file_path: Path,
    extracted_root: Path,
    prompt: str,
    client: genai.Client,
    model: str,
) -> dict[str, Any]:
    checked = tool_check_file(file_path, client, model)
    answer = ""
    if prompt.strip():
        qa_prompt = (
            "You are helping RFQ traversal. Answer based only on the extracted file content.\n"
            f"Question: {prompt.strip()}\n"
            f"File path: {to_relative(file_path, extracted_root)}\n"
            f"File kind: {checked['kind']}\n"
            f"Part candidates: {', '.join(checked['part_candidates']) or 'None'}\n"
            f"Text excerpt:\n{checked['text']}\n\n"
            "Return concise factual text only. If not found, return NOT FOUND."
        )
        qa_response = client.models.generate_content(
            model=model,
            contents=qa_prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        answer = clip_text(qa_response.text or "", 1200)
    return {
        "path": to_relative(file_path, extracted_root),
        "kind": checked["kind"],
        "file_name": checked["file_name"],
        "part_candidates": checked["part_candidates"],
        "text_excerpt": clip_text(checked["text"], 1200),
        "answer": answer,
    }


def execute_agent_action(
    *,
    action: dict[str, Any],
    extracted_root: Path,
    cwd: Path,
    client: genai.Client,
    model: str,
    store: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], Path, bool]:
    action_name = str(action.get("action", "")).strip()
    if not action_name:
        raise ValueError("Missing action")

    if action_name == "ls":
        target = resolve_agent_path(extracted_root, cwd, action.get("path"))
        if not target.is_dir():
            raise ValueError("ls target is not a directory")
        entries = list_dir_entries(target)
        truncated = len(entries) > 300
        return (
            {
                "cwd": to_relative(cwd, extracted_root),
                "path": to_relative(target, extracted_root),
                "entries": entries[:300],
                "truncated": truncated,
            },
            cwd,
            False,
        )

    if action_name == "cd":
        target = resolve_agent_path(extracted_root, cwd, str(action.get("path", "")))
        if not target.is_dir():
            raise ValueError("cd target is not a directory")
        return (
            {
                "cwd": to_relative(target, extracted_root),
            },
            target,
            False,
        )

    if action_name == "readFile":
        target = resolve_agent_path(extracted_root, cwd, str(action.get("path", "")))
        if not target.is_file():
            raise ValueError("readFile target is not a file")
        result = agent_read_file(
            file_path=target,
            extracted_root=extracted_root,
            prompt=str(action.get("prompt", "")),
            client=client,
            model=model,
        )
        return result, cwd, False

    if action_name == "storePart":
        row_payload = action.get("row")
        row_source = row_payload if isinstance(row_payload, dict) else action
        row = normalize_row(row_source)
        if not any([row["primary_part"], row["secondary_part"], row["third_child_part"]]):
            raise ValueError("storePart requires at least one part field")
        tool_store_part(store, row)
        return (
            {
                "stored": {
                    "primary_part": row["primary_part"],
                    "secondary_part": row["secondary_part"],
                    "third_child_part": row["third_child_part"],
                },
                "total_rows": len(store),
            },
            cwd,
            False,
        )

    if action_name == "final":
        return (
            {
                "status": "completed",
                "message": str(action.get("message", "Finalized by agent")),
            },
            cwd,
            True,
        )

    raise ValueError(f"Unsupported action: {action_name}")


def render_agent_wrapper_prompt(
    template_text: str,
    prompt_text: str,
    total_files: int,
    preview_text: str,
) -> str:
    rendered = template_text.replace("{{PROMPT_TEXT}}", prompt_text)
    rendered = rendered.replace("{{TOTAL_FILES}}", str(total_files))
    rendered = rendered.replace("{{FILE_PREVIEW}}", preview_text)
    return rendered


def run_agent_loop(
    *,
    client: genai.Client,
    model: str,
    prompt_text: str,
    agent_wrapper_template: str,
    extracted_root: Path,
    max_tool_calls: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cwd = extracted_root
    store: dict[str, dict[str, Any]] = {}
    traces: list[dict[str, Any]] = []
    history: list[str] = []

    all_files = walk_files_with_tools(extracted_root)
    file_preview = [to_relative(p, extracted_root) for p in all_files[:500]]
    preview_text = "\n".join(file_preview)
    if len(all_files) > 500:
        preview_text += f"\n... (truncated {len(all_files) - 500} more files)"

    base_prompt = render_agent_wrapper_prompt(
        template_text=agent_wrapper_template,
        prompt_text=prompt_text,
        total_files=len(all_files),
        preview_text=preview_text,
    )

    for iteration in range(1, max_tool_calls + 1):
        log_step("AGENT", f"Iteration {iteration} (cwd={to_relative(cwd, extracted_root)})")
        recent_history = "\n\n".join(history[-40:]) if history else "No previous tool calls."
        loop_prompt = (
            base_prompt
            + "\n\nRecent tool history:\n"
            + recent_history
            + "\n\nReturn next action JSON only."
        )
        response = client.models.generate_content(
            model=model,
            contents=loop_prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        response_text = response.text or ""
        model_text_preview = clip_text(response_text, 1400)
        log_step("LLM_TEXT", f"Model response: {model_text_preview}")
        try:
            action = parse_json_response(response_text)
            if not isinstance(action, dict):
                raise ValueError("Action must be a JSON object")
            log_step(
                "TOOL_CALL",
                f"Parsed action JSON: {clip_text(json.dumps(action, ensure_ascii=False), 1400)}",
            )
        except Exception as error:
            error_result = {
                "error": f"Invalid JSON action: {error}",
                "raw_response": clip_text(response_text, 1000),
            }
            history.append(
                "Action: INVALID_JSON\nResult: " + json.dumps(error_result, ensure_ascii=False)
            )
            traces.append(
                {
                    "iteration": iteration,
                    "cwd": to_relative(cwd, extracted_root),
                    "action": "INVALID_JSON",
                    "result": error_result,
                }
            )
            log_step("AGENT", "Invalid action JSON returned by model; retrying")
            continue

        try:
            result, new_cwd, should_finish = execute_agent_action(
                action=action,
                extracted_root=extracted_root,
                cwd=cwd,
                client=client,
                model=model,
                store=store,
            )
            action_name = str(action.get("action", ""))
            log_step("TOOL", f"{action_name} -> success")
        except Exception as error:
            result = {"error": str(error)}
            new_cwd = cwd
            should_finish = False
            action_name = str(action.get("action", ""))
            log_step("TOOL", f"{action_name} -> error: {error}")

        traces.append(
            {
                "iteration": iteration,
                "cwd_before": to_relative(cwd, extracted_root),
                "cwd_after": to_relative(new_cwd, extracted_root),
                "model_text": model_text_preview,
                "action": action,
                "result": result,
            }
        )
        history.append(
            "Action: "
            + json.dumps(action, ensure_ascii=False)
            + "\nResult: "
            + clip_text(json.dumps(result, ensure_ascii=False), 3000)
        )
        cwd = new_cwd

        if should_finish:
            log_step("AGENT", "Final action received from model")
            break
    else:
        log_step("AGENT", f"Reached max tool calls: {max_tool_calls}")

    final_rows = sorted(
        store.values(),
        key=lambda r: (
            r["primary_part"].lower(),
            r["secondary_part"].lower(),
            r["third_child_part"].lower(),
        ),
    )
    return final_rows, traces


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    load_dotenv(repo_root / ".env")
    log_step("START", "RFQ validation pipeline started")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Missing GEMINI_API_KEY in .env", file=sys.stderr)
        return 1

    model = args.model or os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")
    log_step("CONFIG", f"Using Gemini model: {model}")
    zip_path = resolve_zip_path(repo_root, args.zip_file)
    if zip_path.suffix.lower() != ".zip":
        print("Input must be a .zip file", file=sys.stderr)
        return 1
    log_step("INPUT", f"Zip selected: {zip_path}")

    prompt_path = repo_root / "prompts" / "rfq_parts_prompt.txt"
    if not prompt_path.exists():
        print(f"Prompt file missing: {prompt_path}", file=sys.stderr)
        return 1
    log_step("CONFIG", f"Prompt file: {prompt_path}")
    agent_prompt_path = repo_root / "prompts" / "agent_wrapper_prompt.txt"
    if not agent_prompt_path.exists():
        print(f"Agent wrapper prompt missing: {agent_prompt_path}", file=sys.stderr)
        return 1
    log_step("CONFIG", f"Agent wrapper prompt file: {agent_prompt_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = repo_root / "work" / f"{zip_path.stem}_{timestamp}"
    extracted_root = work_dir / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)

    # Step 1: unzip and expand nested archives.
    extract_zip_recursive(zip_path, extracted_root)

    # Step 2: run Gemini tool-using traversal loop.
    client = genai.Client(api_key=api_key)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    agent_wrapper_template = agent_prompt_path.read_text(encoding="utf-8")
    log_step("LLM", "Starting agentic tool loop")
    try:
        final_rows, traces = run_agent_loop(
            client=client,
            model=model,
            prompt_text=prompt_text,
            agent_wrapper_template=agent_wrapper_template,
            extracted_root=extracted_root,
            max_tool_calls=args.max_files,
        )
    except Exception as error:
        print(f"Gemini extraction failed: {error}", file=sys.stderr)
        return 1

    # Step 3: persist tool-call traces and part rows.
    (work_dir / "agent_trace.json").write_text(
        json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log_step("OUTPUT", f"Saved agent_trace.json ({len(traces)} iterations)")

    (work_dir / "parts_store.json").write_text(
        json.dumps(final_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log_step("OUTPUT", f"Saved parts_store.json ({len(final_rows)} rows)")

    default_output = repo_root / "output" / f"{zip_path.stem}_parts.csv"
    output_csv = Path(args.output).resolve() if args.output else default_output
    write_csv(final_rows, output_csv)

    log_step("DONE", f"Agent tool calls executed: {len(traces)}")
    log_step("DONE", f"Rows in CSV: {len(final_rows)}")
    log_step("DONE", f"Output CSV: {output_csv}")

    keep_artifacts = os.environ.get("KEEP_WORK_DIR", "false").lower() == "true"
    if not keep_artifacts:
        shutil.rmtree(work_dir, ignore_errors=True)
        log_step("DONE", "Cleaned work artifacts (set KEEP_WORK_DIR=true to retain).")
    else:
        log_step("DONE", f"Work artifacts kept: {work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
