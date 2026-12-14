
from pathlib import Path
import re

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Knowledge Manager")
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))


def get_categories():
    return sorted(
        [p for p in DATA_DIR.glob("*.md") if p.is_file()],
        key=lambda p: p.stem.lower()
    )


def make_filename(name: str) -> str:
    slug = re.sub(r"[^\w -]", "", name.strip(), flags=re.UNICODE)
    slug = re.sub(r"[\s-]+", "-", slug).strip("-")
    if not slug:
        raise ValueError("Please enter a valid category name.")
    return f"{slug}.md"


def get_category_path(filename: str):
    # Only allow Markdown files directly inside the data directory.
    if Path(filename).name != filename or not filename.endswith(".md"):
        return None

    path = DATA_DIR / filename
    return path if path.is_file() else None


def read_sections(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    sections = []

    headings = [
        i for i, line in enumerate(lines)
        if line.startswith("## ")
    ]

    for section_index, start in enumerate(headings):
        end = headings[section_index + 1] if section_index + 1 < len(headings) else len(lines)
        section_lines = lines[start + 1:end]

        title = lines[start][3:].strip()
        description_lines = []
        columns = []
        rows = []

        table_start = None

        for i, line in enumerate(section_lines):
            if line.strip().startswith("|"):
                table_start = i
                break
            if line.strip():
                description_lines.append(line.strip())

        if table_start is not None and table_start + 1 < len(section_lines):
            header_line = section_lines[table_start]
            separator_line = section_lines[table_start + 1]

            if separator_line.strip().startswith("|"):
                columns = [
                    cell.strip()
                    for cell in header_line.strip().strip("|").split("|")
                ]

                for row_line in section_lines[table_start + 2:]:
                    if row_line.strip().startswith("|"):
                        cells = [
                            cell.strip()
                            for cell in row_line.strip().strip("|").split("|")
                        ]
                        rows.append(cells)

        sections.append({
            "title": title,
            "description": " ".join(description_lines),
            "columns": columns,
            "rows": rows,
            "index": section_index,
        })

    return sections


@app.get("/", response_class=HTMLResponse)
async def home(request: Request, message: str = ""):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "categories": get_categories(),
            "message": message,
        },
    )


@app.post("/categories")
async def create_category(name: str = Form(...)):
    name = name.strip()

    try:
        filename = make_filename(name)
    except ValueError:
        return RedirectResponse(
            url="/?message=Please+enter+a+valid+category+name",
            status_code=303,
        )

    file_path = DATA_DIR / filename

    if file_path.exists():
        return RedirectResponse(
            url="/?message=That+category+already+exists",
            status_code=303,
        )

    file_path.write_text(f"# {name}\n\n", encoding="utf-8")

    return RedirectResponse(
        url="/?message=Category+created+successfully",
        status_code=303,
    )


@app.get("/categories/{filename}", response_class=HTMLResponse)
async def view_category(request: Request, filename: str):
    path = get_category_path(filename)

    if path is None:
        return HTMLResponse("Category not found", status_code=404)

    sections = read_sections(path)

    return templates.TemplateResponse(
        request=request,
        name="category.html",
        context={
            "category": path.stem,
            "filename": filename,
            "sections": sections,
        },
    )


@app.post("/categories/{filename}/sections")
async def create_section(
    filename: str,
    title: str = Form(...),
    description: str = Form(""),
    columns: str = Form(...),
):
    path = get_category_path(filename)

    if path is None:
        return HTMLResponse("Category not found", status_code=404)

    title = title.strip()
    column_names = [c.strip() for c in columns.split(",") if c.strip()]

    if not title or not column_names:
        return RedirectResponse(
            url=f"/categories/{filename}",
            status_code=303,
        )

    # Escape pipe characters so they do not break the Markdown table.
    safe_columns = [c.replace("|", "\\|") for c in column_names]
    table_header = "| " + " | ".join(safe_columns) + " |"
    table_separator = "| " + " | ".join(["---"] * len(safe_columns)) + " |"

    content = (
        f"\n## {title}\n\n"
        f"{description.strip()}\n\n"
        f"{table_header}\n"
        f"{table_separator}\n"
    )

    with path.open("a", encoding="utf-8") as file:
        file.write(content)

    return RedirectResponse(
        url=f"/categories/{filename}",
        status_code=303,
    )


@app.post("/categories/{filename}/rows")
async def add_row(
    filename: str,
    section_index: int = Form(...),
    values: list[str] = Form(...),
):
    path = get_category_path(filename)

    if path is None:
        return HTMLResponse("Category not found", status_code=404)

    lines = path.read_text(encoding="utf-8").splitlines()

    headings = [
        i for i, line in enumerate(lines)
        if line.startswith("## ")
    ]

    if section_index < 0 or section_index >= len(headings):
        return HTMLResponse("Section not found", status_code=404)

    start = headings[section_index]
    end = headings[section_index + 1] if section_index + 1 < len(headings) else len(lines)

    section_lines = lines[start:end]

    table_header_index = next(
        (i for i, line in enumerate(section_lines) if line.strip().startswith("|")),
        None,
    )

    if table_header_index is None or table_header_index + 1 >= len(section_lines):
        return HTMLResponse("This section has no table", status_code=400)

    header_cells = [
        cell.strip()
        for cell in section_lines[table_header_index].strip().strip("|").split("|")
    ]

    if len(values) != len(header_cells):
        return HTMLResponse("The number of values does not match the columns", status_code=400)

    safe_values = [
        value.strip().replace("|", "\\|").replace("\n", " ")
        for value in values
    ]

    new_row = "| " + " | ".join(safe_values) + " |"

    # Insert the new record after the existing table rows.
    insert_at = start + table_header_index + 2

    while insert_at < end and lines[insert_at].strip().startswith("|"):
        insert_at += 1

    lines.insert(insert_at, new_row)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return RedirectResponse(
        url=f"/categories/{filename}",
        status_code=303,
    )


@app.post("/categories/{filename}/rows/{row_index}/edit")
async def edit_row(
    filename: str,
    row_index: int,
    section_index: int = Form(...),
    values: list[str] = Form(...),
):
    path = get_category_path(filename)

    if path is None:
        return HTMLResponse("Category not found", status_code=404)

    lines = path.read_text(encoding="utf-8").splitlines()

    headings = [
        i for i, line in enumerate(lines)
        if line.startswith("## ")
    ]

    if section_index < 0 or section_index >= len(headings):
        return HTMLResponse("Section not found", status_code=404)

    start = headings[section_index]
    end = headings[section_index + 1] if section_index + 1 < len(headings) else len(lines)

    section_lines = lines[start:end]

    table_header_index = next(
        (i for i, line in enumerate(section_lines) if line.strip().startswith("|")),
        None,
    )

    if table_header_index is None or table_header_index + 1 >= len(section_lines):
        return HTMLResponse("Table not found", status_code=400)

    header_cells = [
        cell.strip()
        for cell in section_lines[table_header_index].strip().strip("|").split("|")
    ]

    if len(values) != len(header_cells):
        return HTMLResponse("Column count mismatch", status_code=400)

    data_start = table_header_index + 2
    data_rows = [
        i for i in range(data_start, len(section_lines))
        if section_lines[i].strip().startswith("|")
    ]

    if row_index < 0 or row_index >= len(data_rows):
        return HTMLResponse("Record not found", status_code=404)

    safe_values = [
        value.strip().replace("|", "\\|").replace("\n", " ")
        for value in values
    ]

    updated_row = "| " + " | ".join(safe_values) + " |"
    absolute_row_index = start + data_rows[row_index]

    lines[absolute_row_index] = updated_row
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return RedirectResponse(
        url=f"/categories/{filename}",
        status_code=303,
    )
