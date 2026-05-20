"""
quiz_generator.py  —  Phiên bản tích hợp đầy đủ
=======================================================
Tích hợp 4 module vào 1 file duy nhất:
  1. pdf_to_jsonl      → Bóc tách PDF → JSONL (text, bảng, ảnh, scan/OCR)
  2. excel_to_jsonl    → Bóc tách Excel → JSONL (merged cell, ảnh anchor, group rows)
  3. document_processor→ Đọc JSONL → parts (text + PIL Image) + chia batch
  4. gemini_reader     → Tóm tắt batch bằng Gemini, sinh câu hỏi JSON

Luồng hoạt động chính:
  Upload PDF/Excel  →  Bóc tách → Ghi JSONL  →  Đọc JSONL → Chia batch
  → Gemini tóm tắt từng batch → Merge summary → Sinh Quiz JSON → Trả về client

Yêu cầu cài đặt:
  pip install fastapi uvicorn python-multipart pymupdf pdfplumber openpyxl
             pillow google-genai anthropic pytesseract
"""

# ======================================================================
# IMPORT CHUẨN
# ======================================================================

import base64
import io
import json
import os
import re
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

# Giao diện web + API
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

# Xử lý ảnh
from PIL import Image

# Đọc PDF bằng 2 thư viện:
#   fitz (PyMuPDF)  → text blocks, ảnh nhúng, render scan
#   pdfplumber      → trích bảng chính xác hơn
import fitz
import pdfplumber

# Đọc Excel
from openpyxl import load_workbook

# Google Gemini
from google import genai

# Khắc phục lỗi font tiếng Việt trên terminal Windows
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


# ======================================================================
# ██████╗  CẤU HÌNH TOÀN CỤC
# ======================================================================
# Tất cả biến điều khiển hành vi của hệ thống nằm ở đây.
# Có thể ghi đè bằng biến môi trường (os.getenv) hoặc sửa trực tiếp.
# ======================================================================

# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyAeQWne1MQmyZB66b5gahT38kCFncK_Bok")
MODEL_NAME     = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_RETRIES = int(os.getenv("GEMINI_RETRIES", "3"))
GEMINI_BACKOFF_BASE = float(os.getenv("GEMINI_BACKOFF_BASE_SECONDS", "2.0"))

# --- Thư mục & file đầu ra ---
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "output")       # Lưu ảnh trích từ PDF/Excel
JSONL_OUTPUT = os.getenv("JSONL_OUTPUT", "test_chunks.jsonl")  # File JSONL tạm thời
SUMMARY_CACHE_PATH = os.getenv("SUMMARY_CACHE_PATH", "summaries_cache.json")

# --- Tóm tắt & batch ---
MAX_CHUNKS_PER_BATCH       = int(os.getenv("MAX_CHUNKS_PER_BATCH", "30"))
MAX_TEXT_CHARS_PER_BATCH   = int(os.getenv("MAX_TEXT_CHARS_PER_BATCH", "22000"))
MAX_IMAGES_PER_BATCH       = int(os.getenv("MAX_IMAGES_PER_BATCH", "8"))
IMAGE_THUMBNAIL_SIZE       = int(os.getenv("IMAGE_THUMBNAIL_SIZE", "1024"))
MAX_SUMMARY_CHARS_PER_MERGE= int(os.getenv("MAX_SUMMARY_CHARS_PER_MERGE", "50000"))

# --- PDF bóc tách ---
CAPTION_DISTANCE        = int(os.getenv("CAPTION_DISTANCE", "80"))
CONTEXT_WINDOW          = int(os.getenv("CONTEXT_WINDOW", "2"))
CONTEXT_MAX_CHARS       = int(os.getenv("CONTEXT_MAX_CHARS", "400"))
MIN_IMAGE_SIZE          = int(os.getenv("MIN_IMAGE_SIZE", "50"))
ENABLE_OCR              = os.getenv("ENABLE_OCR", "true").lower() == "true"
ENABLE_CLAUDE_VISION    = os.getenv("ENABLE_CLAUDE_VISION", "false").lower() == "true"
ENABLE_HEADER_FOOTER_REMOVAL = os.getenv("ENABLE_HEADER_FOOTER_REMOVAL", "true").lower() == "true"
CLAUDE_MODEL            = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
OCR_LANG                = os.getenv("OCR_LANG", "vie+eng")
SCAN_TEXT_THRESHOLD     = int(os.getenv("SCAN_TEXT_THRESHOLD", "50"))
RENDER_SCAN_DPI         = int(os.getenv("RENDER_SCAN_DPI", "180"))
MAX_TEXT_CHARS          = int(os.getenv("MAX_TEXT_CHARS", "1800"))
LARGE_PDF_WARNING_PAGES = int(os.getenv("LARGE_PDF_WARNING_PAGES", "200"))
SEND_SCAN_PAGE_IMAGES   = os.getenv("SEND_SCAN_PAGE_IMAGES", "false").lower() == "true"

# --- Excel bóc tách ---
EXCEL_HEADER_ROWS   = int(os.getenv("EXCEL_HEADER_ROWS", "1"))
EXCEL_GROUP_ROWS    = int(os.getenv("EXCEL_GROUP_ROWS", "1"))
SKIP_HIDDEN_SHEETS  = os.getenv("SKIP_HIDDEN_SHEETS", "true").lower() == "true"

# --- Hằng số nội bộ PDF (không đổi theo env) ---
MIN_CAPTION_OVERLAP  = 0.25
MIN_CONTEXT_OVERLAP  = 0.15
MAX_HEADER_TEXT_LEN  = 120
MAX_CAPTION_TEXT_LEN = 220
MIN_TEXT_BLOCK_LEN   = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ======================================================================
# ██████╗  KHỞI TẠO FASTAPI VÀ GEMINI CLIENT
# ======================================================================

app = FastAPI(
    title="AI Quiz Generator API — Tích Hợp Đa Nguồn",
    description="Hỗ trợ PDF (text/scan/bảng/ảnh) và Excel; sinh Quiz bằng Gemini.",
)

# Gemini client khởi tạo lazy (chỉ tạo khi dùng lần đầu)
_gemini_client: genai.Client | None = None

def get_gemini_client() -> genai.Client:
    """Trả về Gemini client singleton, khởi tạo 1 lần duy nhất."""
    global _gemini_client
    if _gemini_client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("Thiếu GEMINI_API_KEY. Set biến môi trường trước khi chạy.")
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


# ======================================================================
# ██████╗  SYSTEM INSTRUCTION (Persona AI)
# ======================================================================
# Đây là "tính cách" và nguyên tắc làm việc của AI.
# Muốn đổi tone, thêm quy tắc → chỉ sửa chuỗi này.
# ======================================================================

SYSTEM_INSTRUCTION = """
Bạn là một chuyên gia khảo thí quốc tế. Hãy phân tích tài liệu và tuân thủ nghiêm ngặt các quy tắc sau:

1. QUY TẮC NGÔN NGỮ (TUYỆT ĐỐI):
   - Nếu tài liệu là môn TIẾNG ANH:
     + Mọi nội dung hiển thị (cau_hoi, lua_chon, dap_an, giai_thich, ngu_lieu, huong_dan_giai, cac_y_chinh)
       PHẢI ĐƯỢC VIẾT BẰNG TIẾNG ANH 100%.
     + KHÔNG ĐƯỢC chèn bất kỳ từ tiếng Việt nào vào phần giá trị (Value).
     + Trong dạng 'dung_sai', giá trị 'tra_loi' phải là "True" hoặc "False".
   - Nếu tài liệu là MÔN KHÁC:
     + Sử dụng TIẾNG VIỆT 100%.
     + Trong dạng 'dung_sai', giá trị 'tra_loi' phải là "Đúng" hoặc "Sai".

2. CẤU TRÚC JSON (GIỮ NGUYÊN KEY TIẾNG VIỆT):
   - Các KEY của JSON phải luôn là:
     "quizzes", "loai", "cau_hoi", "lua_chon", "dap_an", "giai_thich",
     "ngu_lieu", "danh_sach_cau_hoi", "cau_hoi_con", "tra_loi",
     "huong_dan_giai", "cac_y_chinh".

3. NGUYÊN TẮC NỘI DUNG:
   - Chỉ dùng thông tin có trong tài liệu — không bịa định nghĩa, số liệu, tên riêng.
   - Tạo đủ 3 dạng: trac_nghiem, dung_sai, tu_luan.
   - Khi gặp hình ảnh, phải liên kết với caption/OCR/ngữ cảnh xung quanh.
   - Khi gặp bảng/Excel, phải đọc theo hàng/cột và giữ tên sheet, số dòng nếu có.
   - Nếu thông tin thiếu hoặc không chắc, hãy nói rõ là không đủ dữ liệu.
"""


# ======================================================================
# ██████╗  UTILITIES DÙNG CHUNG
# ======================================================================
# Các hàm tiện ích nhỏ được dùng xuyên suốt trong nhiều module bên dưới.
# ======================================================================

def clean_text(text: Any) -> str:
    """
    Chuẩn hóa chuỗi văn bản:
      - Bỏ null byte (thường xuất hiện khi đọc file nhị phân)
      - Gộp nhiều dấu cách/tab thành 1
      - Gộp quá 2 dòng trống thành 2
      - Strip đầu/cuối
    """
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def safe_json_dumps(obj: dict) -> str:
    """Serialize dict thành JSON UTF-8, không escape ký tự non-ASCII."""
    return json.dumps(obj, ensure_ascii=False)


def compact_json_rows(rows: list[dict], limit: int = 30) -> str:
    """
    Serialize danh sách rows thành JSON compact (không indent) để tiết kiệm token.
    Nếu rows > limit thì báo số dòng còn lại.
    """
    if not rows:
        return ""
    clipped = rows[:limit]
    text = json.dumps(clipped, ensure_ascii=False, separators=(",", ":"))
    if len(rows) > limit:
        text += f"\n... còn {len(rows) - limit} dòng khác"
    return text


def extract_json_from_text(raw: str) -> Any:
    """
    Parse JSON từ text trả về của AI.
    Xử lý các trường hợp phổ biến:
      - AI bọc trong markdown ```json ... ```
      - JSON là object {...}
      - JSON là array [...]
    Trả về None nếu không parse được.
    """
    if not raw:
        return None
    raw = raw.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fallback: tìm object JSON
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    # Fallback: tìm array JSON
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ======================================================================
# ██████╗  MODULE 1: PDF → JSONL
# ======================================================================
# Chuyển file PDF thành danh sách chunk dạng dict (chưa ghi file).
# Mỗi chunk có chunk_type: "text" | "image" | "table" |
#                          "page_scan_ocr" | "scan_page_no_ocr"
#
# Pipeline:
#   1. Mở PDF bằng fitz + pdfplumber
#   2. Với mỗi trang: phát hiện scan hay text
#      - Trang scan: render ảnh → OCR → tạo page_scan_ocr chunk
#      - Trang text: trích bảng (pdfplumber) + ảnh nhúng + text block
#   3. Với ảnh nhúng: tìm caption gần nhất, lấy context trước/sau,
#      OCR ảnh, tùy chọn gọi Claude Vision để mô tả
# ======================================================================

# --- Cấu trúc dữ liệu nội bộ cho PDF ---

@dataclass
class TextBlock:
    """Đại diện cho một khối văn bản trên trang PDF."""
    text: str
    bbox: tuple        # (x0, y0, x1, y1) tính bằng điểm PDF
    block_idx: int     # Chỉ số block trong trang
    page_num: int      # Trang (1-based)


@dataclass
class ImageChunk:
    """Đại diện cho một ảnh nhúng được trích từ PDF."""
    image_path: str
    bbox: tuple
    page_num: int
    xref: int          # ID ảnh trong file PDF (dùng để tránh duplicate)
    width: int = 0
    height: int = 0
    image_text_ocr: str = ""       # Kết quả OCR trên ảnh
    caption: str = ""              # Caption tìm được gần ảnh
    caption_position: str = ""     # "above" | "below" | "above (heuristic)"
    labels_in_image: str = ""      # Ký hiệu/nhãn trong ảnh (từ Claude Vision)
    ai_description: str = ""       # Mô tả ảnh từ Claude Vision
    context_before: str = ""       # Văn bản trước ảnh (trong cùng cột)
    context_after: str = ""        # Văn bản sau ảnh


# --- Hàm tiện ích riêng cho PDF ---

def _chunk_long_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> list[str]:
    """
    Chia text dài thành nhiều chunk nhỏ.
    Ưu tiên cắt theo đoạn → câu → ký tự (tránh cắt giữa từ).
    """
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for p in paragraphs:
        if len(current) + len(p) + 2 <= max_chars:
            current = f"{current}\n\n{p}".strip()
        else:
            if current:
                chunks.append(current)
            if len(p) <= max_chars:
                current = p
            else:
                sentences = re.split(r"(?<=[.!?])\s+", p)
                current = ""
                for sent in sentences:
                    if len(current) + len(sent) + 1 <= max_chars:
                        current = f"{current} {sent}".strip()
                    else:
                        if current:
                            chunks.append(current)
                        if len(sent) > max_chars:
                            for i in range(0, len(sent), max_chars):
                                part = sent[i:i + max_chars].strip()
                                if part:
                                    chunks.append(part)
                            current = ""
                        else:
                            current = sent
    if current:
        chunks.append(current)
    return chunks


def _looks_like_caption(text: str) -> bool:
    """
    Trả True nếu text có dấu hiệu là caption ảnh/bảng/sơ đồ.
    Dùng regex khớp các tiền tố phổ biến: "Hình 1", "Figure 2", "Bảng 3"...
    """
    text = clean_text(text)
    if not text or len(text) > MAX_CAPTION_TEXT_LEN:
        return False
    patterns = [
        r"^(hình|hinh)\s*\d*",
        r"^(fig\.?|figure)\s*\d*",
        r"^(bảng|bang|table)\s*\d*",
        r"^(sơ đồ|so do|biểu đồ|bieu do|đồ thị|do thi)\s*\d*",
        r"^(minh họa|minh hoa|ví dụ|vi du)\s*\d*",
    ]
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _horizontal_overlap_ratio(a: tuple, b: tuple) -> float:
    """
    Tính tỉ lệ chồng lấp ngang giữa 2 bounding box.
    Dùng để xác định 2 element có nằm cùng cột hay không.
    """
    ax0, _, ax1, _ = a
    bx0, _, bx1, _ = b
    overlap = max(0, min(ax1, bx1) - max(ax0, bx0))
    min_width = max(1, min(ax1 - ax0, bx1 - bx0))
    return overlap / min_width


# --- OCR ---

def _ocr_image(image_path: str) -> str:
    """
    Chạy OCR trên ảnh bằng Tesseract.
    Trả chuỗi rỗng nếu ENABLE_OCR=false hoặc pytesseract chưa cài.
    """
    if not ENABLE_OCR:
        return ""
    try:
        import pytesseract
        img = Image.open(image_path)
        raw = pytesseract.image_to_string(img, lang=OCR_LANG).strip()
        return clean_text(" ".join(line.strip() for line in raw.splitlines() if line.strip()))
    except ImportError:
        warnings.warn("pytesseract chưa cài. Bỏ qua OCR. Cài: pip install pytesseract")
    except Exception as e:
        warnings.warn(f"OCR lỗi với {Path(image_path).name}: {e}")
    return ""


# --- Claude Vision (tuỳ chọn) ---

@lru_cache(maxsize=1)
def _get_anthropic_client():
    """
    Tạo Anthropic client singleton (chỉ khởi tạo 1 lần).
    Trả None nếu thiếu API key hoặc chưa cài thư viện.
    """
    try:
        import anthropic
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            warnings.warn("Thiếu ANTHROPIC_API_KEY. Tắt Claude Vision.")
            return None
        return anthropic.Anthropic(api_key=api_key)
    except ImportError:
        warnings.warn("anthropic chưa cài. Cài: pip install anthropic")
        return None


_DEFAULT_VISION_RESULT = {
    "caption": "", "description": "",
    "labels_in_image": "", "caption_index": -1,
}


def _claude_analyze_image(
    image_path: str,
    candidate_texts: list[str],
    page_num: int,
    ocr_text: str,
) -> dict:
    """
    Gọi Claude Vision để phân tích ảnh:
      - Xác định caption nào trong danh sách candidate_texts là caption của ảnh
      - Mô tả ngắn nội dung ảnh
      - Liệt kê ký hiệu/nhãn trong ảnh
    Trả _DEFAULT_VISION_RESULT nếu ENABLE_CLAUDE_VISION=false hoặc lỗi.
    """
    if not ENABLE_CLAUDE_VISION:
        return _DEFAULT_VISION_RESULT.copy()

    client = _get_anthropic_client()
    if client is None:
        return _DEFAULT_VISION_RESULT.copy()

    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.standard_b64encode(f.read()).decode()

        ext  = Path(image_path).suffix.lower().lstrip(".")
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
                "png": "image/png",  "gif": "image/gif",
                "webp": "image/webp"}.get(ext, "image/png")

        candidates_str = (
            "\n".join(f"[{i}] {t}" for i, t in enumerate(candidate_texts))
            if candidate_texts else "(không có text gần ảnh)"
        )
        ocr_hint = f"\nOCR đọc được trong ảnh: {ocr_text}" if ocr_text else ""

        prompt = f"""
Bạn đang phân tích một hình ảnh trích từ trang {page_num} của tài liệu PDF.
{ocr_hint}

Các đoạn text xuất hiện gần hình ảnh (có thể là caption):
{candidates_str}

Trả về đúng JSON, không thêm giải thích:
{{
  "caption_index": <index của text là caption hoặc -1>,
  "caption": "<caption chính xác hoặc chuỗi rỗng>",
  "description": "<mô tả 1-2 câu nội dung hình>",
  "labels_in_image": "<ký hiệu/nhãn nhìn thấy trong ảnh>"
}}

Caption là text đặt tên/mô tả hình: "Hình 1", "Figure 2", "Sơ đồ...", v.v.
Nếu không chắc, dùng caption_index = -1.
"""
        resp = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image",
                     "source": {"type": "base64", "media_type": mime, "data": img_b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        parsed = extract_json_from_text(resp.content[0].text.strip())
        return {
            "caption":         clean_text(parsed.get("caption", "")),
            "description":     clean_text(parsed.get("description", "")),
            "labels_in_image": clean_text(parsed.get("labels_in_image", "")),
            "caption_index":   int(parsed.get("caption_index", -1)),
        }

    except Exception as e:
        warnings.warn(f"Claude Vision lỗi với {Path(image_path).name}: {e}")

    return _DEFAULT_VISION_RESULT.copy()


# --- Trích text blocks từ trang PDF ---

def _extract_text_blocks(page: fitz.Page, page_num: int) -> list[TextBlock]:
    """
    Đọc tất cả text blocks từ một trang PDF.
    Mỗi block là một vùng văn bản liên tục (nhóm dòng/đoạn).
    Bỏ qua block quá ngắn (< MIN_TEXT_BLOCK_LEN ký tự).
    """
    result: list[TextBlock] = []
    try:
        page_dict = page.get_text("dict")
    except Exception as e:
        warnings.warn(f"[p{page_num}] Không đọc được text blocks: {e}")
        return result

    for b_idx, block in enumerate(page_dict.get("blocks", [])):
        if block.get("type") != 0:
            continue  # Bỏ qua block ảnh (type=1)

        lines = []
        for line in block.get("lines", []):
            line_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if line_text.strip():
                lines.append(line_text.strip())

        text = clean_text("\n".join(lines))
        if len(text) >= MIN_TEXT_BLOCK_LEN:
            result.append(TextBlock(
                text=text,
                bbox=tuple(block.get("bbox", (0, 0, 0, 0))),
                block_idx=b_idx,
                page_num=page_num,
            ))
    return result


def _remove_simple_header_footer(
    all_pages_blocks: list[list[TextBlock]],
    min_repeat_ratio: float = 0.6,
) -> list[list[TextBlock]]:
    """
    Loại bỏ header/footer: text ngắn xuất hiện ở >= 60% số trang.
    Cần ít nhất 3 trang để phát hiện.
    """
    page_count = len(all_pages_blocks)
    if page_count < 3:
        return all_pages_blocks

    freq: dict[str, int] = {}
    for blocks in all_pages_blocks:
        for tb in blocks:
            txt = clean_text(tb.text).lower()
            if len(txt) <= MAX_HEADER_TEXT_LEN:
                freq[txt] = freq.get(txt, 0) + 1

    repeated = {
        t for t, c in freq.items()
        if c / page_count >= min_repeat_ratio
    }

    return [
        [tb for tb in blocks
         if not (clean_text(tb.text).lower() in repeated
                 and len(clean_text(tb.text)) <= MAX_HEADER_TEXT_LEN)]
        for blocks in all_pages_blocks
    ]


def _load_text_blocks_for_document(doc: fitz.Document) -> list[list[TextBlock]]:
    """
    Load text blocks toàn bộ PDF vào RAM (cần cho remove_header_footer).
    Cảnh báo khi PDF lớn vì tốn bộ nhớ.
    """
    if ENABLE_HEADER_FOOTER_REMOVAL and doc.page_count > LARGE_PDF_WARNING_PAGES:
        warnings.warn(
            f"PDF lớn ({doc.page_count} trang): load toàn bộ text blocks vào RAM. "
            "Set ENABLE_HEADER_FOOTER_REMOVAL=false để tắt."
        )

    all_pages = [_extract_text_blocks(doc[i], i + 1) for i in range(doc.page_count)]

    if ENABLE_HEADER_FOOTER_REMOVAL:
        all_pages = _remove_simple_header_footer(all_pages)

    return all_pages


# --- Caption & Context ---

def _find_caption_candidates(
    img: ImageChunk,
    text_blocks: list[TextBlock],
) -> dict:
    """
    Tìm text block gần ảnh nhất ở phía trên và phía dưới.
    Chỉ xét text có chồng lấp ngang >= MIN_CAPTION_OVERLAP (cùng cột).
    """
    above_candidates: list[tuple[float, TextBlock]] = []
    below_candidates: list[tuple[float, TextBlock]] = []
    _, iy0, _, iy1 = img.bbox

    for tb in text_blocks:
        _, ty0, _, ty1 = tb.bbox
        if _horizontal_overlap_ratio(img.bbox, tb.bbox) < MIN_CAPTION_OVERLAP:
            continue
        gap_below = ty0 - iy1
        gap_above = iy0 - ty1
        if 0 <= gap_below <= CAPTION_DISTANCE:
            below_candidates.append((gap_below, tb))
        elif 0 <= gap_above <= CAPTION_DISTANCE:
            above_candidates.append((gap_above, tb))

    closest_above = min(above_candidates, key=lambda x: x[0])[1] if above_candidates else None
    closest_below = min(below_candidates, key=lambda x: x[0])[1] if below_candidates else None
    return {"above": closest_above, "below": closest_below}


def _get_context_window(
    img: ImageChunk,
    text_blocks: list[TextBlock],
) -> tuple[str, str]:
    """
    Lấy văn bản trước/sau ảnh (ngữ cảnh).
    Ưu tiên block cùng cột; nếu không có thì lấy toàn trang.
    """
    same_col = [
        tb for tb in text_blocks
        if _horizontal_overlap_ratio(img.bbox, tb.bbox) >= MIN_CONTEXT_OVERLAP
    ]
    candidates = same_col if same_col else text_blocks
    sorted_blocks = sorted(candidates, key=lambda b: (b.bbox[1], b.bbox[0]))

    before = [b for b in sorted_blocks if b.bbox[3] < img.bbox[1]]
    after  = [b for b in sorted_blocks if b.bbox[1] > img.bbox[3]]

    ctx_before = clean_text(" ".join(b.text for b in before[-CONTEXT_WINDOW:]))
    ctx_after  = clean_text(" ".join(b.text for b in after[:CONTEXT_WINDOW]))
    return ctx_before, ctx_after


# --- Trích ảnh nhúng từ trang PDF ---

def _extract_embedded_images(
    doc: fitz.Document,
    page: fitz.Page,
    page_idx: int,
    media_folder: str,
) -> list[ImageChunk]:
    """
    Trích tất cả ảnh nhúng trên một trang PDF.
    Bỏ qua ảnh nhỏ hơn MIN_IMAGE_SIZE (px) vì thường là icon/watermark.
    Dùng xref để deduplicate ảnh xuất hiện nhiều lần.
    """
    chunks: list[ImageChunk] = []
    seen: set[int] = set()

    for img_info in page.get_images(full=True):
        xref = img_info[0]
        if xref in seen:
            continue
        seen.add(xref)

        try:
            base_img = doc.extract_image(xref)
            ext    = base_img.get("ext", "png")
            width  = base_img.get("width", 0)
            height = base_img.get("height", 0)

            if width < MIN_IMAGE_SIZE or height < MIN_IMAGE_SIZE:
                continue

            fname = f"page_{page_idx + 1}_xref_{xref}.{ext}"
            path  = os.path.join(media_folder, fname)
            with open(path, "wb") as f:
                f.write(base_img["image"])

            rects = page.get_image_rects(xref)
            bbox  = tuple(rects[0]) if rects else (0, 0, 0, 0)

            chunks.append(ImageChunk(
                image_path=path, bbox=bbox,
                page_num=page_idx + 1, xref=xref,
                width=width, height=height,
            ))

        except Exception as e:
            warnings.warn(f"[p{page_idx + 1}] Không trích được ảnh xref {xref}: {e}")

    return chunks


def _render_page_as_image(page: fitz.Page, page_num: int, media_folder: str) -> str:
    """
    Render một trang PDF thành ảnh PNG với DPI = RENDER_SCAN_DPI.
    Dùng cho trang scan không có text layer.
    """
    zoom = RENDER_SCAN_DPI / 72
    pix  = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    path = os.path.join(media_folder, f"page_{page_num}_scan.png")
    pix.save(path)
    return path


def _build_image_embedding(img: ImageChunk) -> str:
    """Xây dựng embedding_text cho chunk ảnh: nối caption, OCR, mô tả, context."""
    parts = [f"[Page {img.page_num}]", "[Image]"]
    if img.caption:
        parts.append(f"Caption: {img.caption}")
    if img.labels_in_image:
        parts.append(f"Ký hiệu: {img.labels_in_image}")
    if img.ai_description:
        parts.append(f"Mô tả: {img.ai_description}")
    if img.image_text_ocr and img.image_text_ocr != img.labels_in_image:
        parts.append(f"Text trong ảnh: {img.image_text_ocr}")
    if img.context_before:
        parts.append(f"Ngữ cảnh trước: {img.context_before[-CONTEXT_MAX_CHARS:]}")
    if img.context_after:
        parts.append(f"Ngữ cảnh sau: {img.context_after[:CONTEXT_MAX_CHARS]}")
    return clean_text(" | ".join(parts))


# --- Trích bảng ---

def _extract_tables(
    plumber_pdf: pdfplumber.PDF,
    page_idx: int,
    page_num: int,
) -> list[dict]:
    """
    Trích bảng từ trang PDF bằng pdfplumber.
    Trả về danh sách chunk dict dạng {"chunk_type": "table", "headers": [...], "rows": [...]}.
    Bỏ qua bảng có < 2 dòng (chỉ có header mà không có dữ liệu).
    """
    chunks: list[dict] = []
    try:
        if page_idx >= len(plumber_pdf.pages):
            return []
        pl     = plumber_pdf.pages[page_idx]
        tables = pl.extract_tables()
        try:
            bboxes = [t.bbox for t in pl.find_tables()]
        except Exception:
            bboxes = []

        for t_idx, table in enumerate(tables):
            if not table or len(table) < 2:
                continue

            headers = [
                clean_text(c) if c else f"col_{i}"
                for i, c in enumerate(table[0])
            ]
            rows: list[dict] = []
            for row in table[1:]:
                if not row or not any(row):
                    continue
                rows.append({
                    (headers[i] if i < len(headers) else f"col_{i}"): clean_text(cell) if cell else ""
                    for i, cell in enumerate(row)
                })
            if not rows:
                continue

            preview = " | ".join(
                " ".join(f"{k}: {v}" for k, v in r.items() if v)
                for r in rows[:3]
            )
            chunks.append({
                "chunk_id":      f"page_{page_num}_table_{t_idx + 1}",
                "page":          page_num,
                "chunk_type":    "table",
                "headers":       headers,
                "rows":          rows,
                "bbox":          list(bboxes[t_idx]) if t_idx < len(bboxes) else [],
                "embedding_text": clean_text(f"[Page {page_num}] [Table] {preview}"),
            })
    except Exception as e:
        warnings.warn(f"[p{page_num}] Lỗi trích bảng: {e}")
    return chunks


def _page_is_likely_scanned(page: fitz.Page) -> bool:
    """Trang có ít hơn SCAN_TEXT_THRESHOLD ký tự text → coi là trang scan."""
    return len(clean_text(page.get_text("text"))) < SCAN_TEXT_THRESHOLD


# --- Hàm chính: PDF bytes → list[dict] chunks ---

def pdf_bytes_to_chunks(
    file_bytes: bytes,
    file_name: str,
    media_folder: str,
) -> list[dict]:
    """
    Bóc tách toàn bộ nội dung PDF từ bytes thành danh sách chunks.
    Đây là entry point chính cho module PDF.

    Tham số:
        file_bytes   : nội dung file PDF dạng bytes
        file_name    : tên file gốc (dùng trong chunk_id)
        media_folder : thư mục lưu ảnh trích ra

    Trả về: list[dict], mỗi dict là một chunk với đầy đủ metadata.
    """
    chunks: list[dict] = []

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    meta = {
        "title":       (doc.metadata or {}).get("title", ""),
        "author":      (doc.metadata or {}).get("author", ""),
        "total_pages": doc.page_count,
        "source_file": file_name,
    }

    all_pages_blocks = _load_text_blocks_for_document(doc)

    # Mở pdfplumber từ bytes để trích bảng
    with pdfplumber.open(io.BytesIO(file_bytes)) as plumber_pdf:

        for page_idx in range(doc.page_count):
            page     = doc[page_idx]
            page_num = page_idx + 1

            print(f"  [PDF] {file_name} - Trang {page_num}/{doc.page_count}...", end=" ", flush=True)

            # ── Trang scan: không có text layer ──
            if _page_is_likely_scanned(page):
                scan_path = _render_page_as_image(page, page_num, media_folder)
                ocr_text  = _ocr_image(scan_path)

                if ocr_text:
                    for part_idx, part in enumerate(_chunk_long_text(ocr_text), start=1):
                        chunk = {
                            "chunk_id":   f"{file_name}_page_{page_num}_scan_ocr_{part_idx}",
                            "file_name":  file_name,
                            "page":       page_num,
                            "chunk_type": "page_scan_ocr",
                            "image_path": scan_path,
                            "text":       part,
                            "embedding_text": f"[Page {page_num}] [Scan OCR]\n{part}",
                            "doc_metadata": meta,
                        }
                        chunks.append(chunk)
                else:
                    reason = "OCR is disabled." if not ENABLE_OCR else "OCR produced empty text."
                    chunks.append({
                        "chunk_id":   f"{file_name}_page_{page_num}_scan_no_ocr",
                        "file_name":  file_name,
                        "page":       page_num,
                        "chunk_type": "scan_page_no_ocr",
                        "image_path": scan_path,
                        "text":       "",
                        "note":       reason,
                        "embedding_text": f"[Page {page_num}] [Scan page] {reason}",
                        "doc_metadata": meta,
                    })
                print("scan")
                continue  # Trang scan không xử lý tables/text blocks

            # ── Trang text: trích bảng ──
            for table_chunk in _extract_tables(plumber_pdf, page_idx, page_num):
                table_chunk["file_name"]    = file_name
                table_chunk["doc_metadata"] = meta
                chunks.append(table_chunk)

            # ── Trang text: trích ảnh nhúng ──
            text_blocks = all_pages_blocks[page_idx]
            img_chunks  = _extract_embedded_images(doc, page, page_idx, media_folder)
            used_as_caption: set[int] = set()

            for img in img_chunks:
                img.image_text_ocr = _ocr_image(img.image_path)

                nearby = _find_caption_candidates(img, text_blocks)
                img.context_before, img.context_after = _get_context_window(img, text_blocks)

                candidate_texts: list[str] = []
                candidate_map:   dict[int, tuple] = {}
                for pos, tb in [("above", nearby["above"]), ("below", nearby["below"])]:
                    if tb:
                        idx = len(candidate_texts)
                        candidate_texts.append(tb.text)
                        candidate_map[idx] = (pos, tb)

                cv      = _claude_analyze_image(img.image_path, candidate_texts, page_num, img.image_text_ocr)
                cap_idx = cv.get("caption_index", -1)

                if cap_idx >= 0 and cap_idx in candidate_map:
                    pos, tb = candidate_map[cap_idx]
                    img.caption          = clean_text(cv.get("caption") or tb.text)
                    img.caption_position = pos
                    used_as_caption.add(tb.block_idx)
                else:
                    for pos, tb in [("below", nearby["below"]), ("above", nearby["above"])]:
                        if tb and _looks_like_caption(tb.text):
                            img.caption          = tb.text
                            img.caption_position = f"{pos} (heuristic)"
                            used_as_caption.add(tb.block_idx)
                            break

                img.labels_in_image = clean_text(cv.get("labels_in_image", ""))
                img.ai_description  = clean_text(cv.get("description", ""))

                chunks.append({
                    "chunk_id":         f"{file_name}_page_{page_num}_img_{img.xref}",
                    "file_name":        file_name,
                    "page":             page_num,
                    "chunk_type":       "image",
                    "image_path":       img.image_path,
                    "image_size":       {"width": img.width, "height": img.height},
                    "bbox":             list(img.bbox),
                    "caption":          img.caption,
                    "caption_position": img.caption_position,
                    "labels_in_image":  img.labels_in_image,
                    "ai_description":   img.ai_description,
                    "image_text_ocr":   img.image_text_ocr,
                    "context_before":   img.context_before,
                    "context_after":    img.context_after,
                    "embedding_text":   _build_image_embedding(img),
                    "doc_metadata":     meta,
                })

            # ── Trang text: ghi text blocks ──
            for tb in text_blocks:
                block_is_caption = tb.block_idx in used_as_caption
                for part_idx, part in enumerate(_chunk_long_text(tb.text), start=1):
                    chunks.append({
                        "chunk_id":                 f"{file_name}_page_{page_num}_text_{tb.block_idx}_{part_idx}",
                        "file_name":                file_name,
                        "page":                     page_num,
                        "chunk_type":               "text",
                        "text":                     part,
                        "bbox":                     list(tb.bbox),
                        "is_caption":               block_is_caption,
                        "caption_parent_block_idx": tb.block_idx if block_is_caption else None,
                        "embedding_text":           f"[Page {page_num}]\n{part}",
                        "doc_metadata":             meta,
                    })

            print(f"imgs={len(img_chunks)} texts={len(text_blocks)}")

    doc.close()
    return chunks


# ======================================================================
# ██████╗  MODULE 2: EXCEL → JSONL
# ======================================================================
# Chuyển file Excel thành danh sách chunk dict.
# Hỗ trợ:
#   - Multi-level header (EXCEL_HEADER_ROWS dòng đầu là header)
#   - Merged cells: fill đúng vùng merge, không ffill cả cột
#   - Ảnh gắn theo anchor row/range (không gắn vào mọi dòng)
#   - GROUP_ROWS: gom nhiều dòng thành 1 chunk (hữu ích khi câu hỏi = nhiều dòng)
#   - Detect định dạng ảnh bằng magic bytes
# ======================================================================

# --- Phát hiện định dạng ảnh ---

_MAGIC_BYTES_EXCEL: list[tuple] = [
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff",       ".jpg"),
    (b"GIF87a",             ".gif"),
    (b"GIF89a",             ".gif"),
    (b"BM",                 ".bmp"),
    (b"II*\x00",            ".tiff"),
    (b"MM\x00*",            ".tiff"),
]

_CONTENT_TYPE_MAP_EXCEL = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg",
    "image/gif": ".gif", "image/bmp": ".bmp",  "image/tiff": ".tiff",
    "image/webp": ".webp",
}


def _detect_ext_from_bytes(data: bytes) -> str:
    """Phát hiện định dạng ảnh từ magic bytes (header nhị phân)."""
    if not data:
        return ".png"
    for magic, ext in _MAGIC_BYTES_EXCEL:
        if data.startswith(magic):
            return ext
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def _get_excel_image_ext(img, data: bytes | None = None) -> str:
    """Lấy extension ảnh Excel: ưu tiên magic bytes, fallback content_type."""
    if data:
        return _detect_ext_from_bytes(data)
    try:
        ct = getattr(img, "content_type", "") or ""
        for mime, ext in _CONTENT_TYPE_MAP_EXCEL.items():
            if mime in ct:
                return ext
    except Exception:
        pass
    return ".png"


def _get_excel_image_bytes(img) -> bytes | None:
    """Đọc bytes dữ liệu ảnh từ openpyxl image object."""
    try:
        return img._data()
    except Exception as e:
        warnings.warn(f"Không đọc được bytes ảnh Excel: {e}")
        return None


def _get_image_anchor_row_range(img) -> tuple[int, int] | None:
    """
    Lấy range dòng (1-based) mà ảnh openpyxl đang anchor vào.
    Trả None nếu không xác định được.
    """
    try:
        anchor = img.anchor
        if not hasattr(anchor, "_from"):
            return None
        start_row = int(anchor._from.row) + 1
        end_row   = int(anchor._to.row) + 1 if hasattr(anchor, "_to") and anchor._to else start_row
        return start_row, max(start_row, end_row)
    except Exception:
        return None


# --- Merged cells ---

def _build_merged_value_map(ws) -> dict[tuple[int, int], Any]:
    """
    Tạo mapping (row, col) → value cho tất cả ô trong vùng merged cells.
    Giá trị lấy từ ô trên-trái của vùng merge (top-left cell).
    """
    merged_map: dict[tuple[int, int], Any] = {}
    for rng in ws.merged_cells.ranges:
        top_left = ws.cell(row=rng.min_row, column=rng.min_col).value
        for r in range(rng.min_row, rng.max_row + 1):
            for c in range(rng.min_col, rng.max_col + 1):
                merged_map[(r, c)] = top_left
    return merged_map


def _get_cell_value(ws, merged_map: dict, row: int, col: int) -> Any:
    """Đọc giá trị ô, ưu tiên giá trị thực, fallback sang merged_map."""
    value = ws.cell(row=row, column=col).value
    if value is not None:
        return value
    return merged_map.get((row, col), "")


# --- Headers ---

def _build_excel_headers(ws, merged_map: dict, header_rows: int) -> list[str]:
    """
    Xây dựng danh sách tên cột từ N dòng header đầu tiên.
    Nhiều dòng → nối bằng '_'. Trùng tên → thêm số thứ tự.
    """
    raw_headers = []
    for col in range(1, ws.max_column + 1):
        parts = [
            clean_text(_get_cell_value(ws, merged_map, row, col))
            for row in range(1, header_rows + 1)
        ]
        parts = [p for p in parts if p and p.lower() != "none"]
        raw_headers.append("_".join(parts).strip("_") or f"col_{col}")

    seen: dict[str, int] = {}
    unique: list[str] = []
    for h in raw_headers:
        if h not in seen:
            seen[h] = 1
            unique.append(h)
        else:
            seen[h] += 1
            unique.append(f"{h}_{seen[h]}")
    return unique


# --- Ảnh Excel ---

def _extract_excel_images_by_row(
    ws, sheet_name: str, media_folder: str
) -> dict[int, list[str]]:
    """
    Trích tất cả ảnh trong sheet, mapping mỗi ảnh vào các dòng mà nó anchor.
    Ảnh spanning nhiều dòng được gắn vào toàn bộ range.
    """
    images_by_row: dict[int, list[str]] = {}
    safe_sheet = re.sub(r"[^a-zA-Z0-9_\-]", "_", sheet_name)

    for i, img in enumerate(getattr(ws, "_images", [])):
        row_range = _get_image_anchor_row_range(img)
        if row_range is None:
            warnings.warn(f"[{sheet_name}] Không lấy được anchor ảnh {i}. Bỏ qua.")
            continue

        data = _get_excel_image_bytes(img)
        if not data:
            continue

        start_row, end_row = row_range
        ext = _get_excel_image_ext(img, data)
        image_path = os.path.join(media_folder, f"{safe_sheet}_row_{start_row}_{end_row}_img_{i}{ext}")

        try:
            with open(image_path, "wb") as f:
                f.write(data)
            for row in range(start_row, end_row + 1):
                images_by_row.setdefault(row, []).append(image_path)
        except Exception as e:
            warnings.warn(f"[{sheet_name}] Không lưu được ảnh {i}: {e}")

    return images_by_row


def _collect_images_for_row_group(
    images_by_row: dict[int, list[str]],
    start_row: int,
    end_row: int,
) -> list[str]:
    """Gom ảnh trong nhóm dòng [start_row..end_row], deduplicate."""
    seen: set[str] = set()
    result: list[str] = []
    for row in range(start_row, end_row + 1):
        for path in images_by_row.get(row, []):
            if path not in seen:
                seen.add(path)
                result.append(path)
    return result


# --- Embedding text cho Excel ---

def _build_excel_row_embedding(sheet: str, row_data: dict, images: list[str]) -> str:
    fields = " | ".join(f"{k}: {clean_text(v)}" for k, v in row_data.items() if clean_text(v))
    parts = [f"[Sheet: {sheet}]"]
    if fields:
        parts.append(fields)
    if images:
        parts.append(f"[Images: {len(images)} ảnh gắn theo dòng này]")
    return " ".join(parts).strip()


def _build_excel_group_embedding(sheet: str, rows: list[dict], images: list[str]) -> str:
    parts = [f"[Sheet: {sheet}] [Grouped rows: {len(rows)}]"]
    for item in rows:
        row_text = " | ".join(
            f"{k}: {clean_text(v)}"
            for k, v in item["data"].items() if clean_text(v)
        )
        if row_text:
            parts.append(f"[Excel row {item['excel_row']}] {row_text}")
    if images:
        parts.append(f"[Images: {len(images)} ảnh]")
    return "\n".join(parts).strip()


# --- Hàm chính: Excel bytes → list[dict] chunks ---

def excel_bytes_to_chunks(
    file_bytes: bytes,
    file_name: str,
    media_folder: str,
    header_rows: int = EXCEL_HEADER_ROWS,
    group_rows: int  = EXCEL_GROUP_ROWS,
) -> list[dict]:
    """
    Bóc tách toàn bộ nội dung Excel từ bytes thành danh sách chunks.
    Đây là entry point chính cho module Excel.

    Tham số:
        file_bytes   : nội dung file .xlsx dạng bytes
        file_name    : tên file gốc
        media_folder : thư mục lưu ảnh
        header_rows  : số dòng header ở đầu sheet
        group_rows   : gom bao nhiêu dòng dữ liệu thành 1 chunk
                       (=1 mặc định: mỗi dòng = 1 chunk)

    Trả về: list[dict], mỗi dict là một chunk excel_row hoặc excel_row_group.
    """
    chunks: list[dict] = []
    wb = load_workbook(io.BytesIO(file_bytes), read_only=False, data_only=True)

    try:
        for ws in wb.worksheets:
            sheet = ws.title

            if SKIP_HIDDEN_SHEETS and ws.sheet_state != "visible":
                print(f"  [Excel] Skip hidden sheet: {sheet}")
                continue

            print(f"  [Excel] Đọc sheet: {sheet}")

            merged_map    = _build_merged_value_map(ws)
            headers       = _build_excel_headers(ws, merged_map, header_rows)
            images_by_row = _extract_excel_images_by_row(ws, sheet, media_folder)
            pending: list[dict] = []

            for excel_row in range(header_rows + 1, ws.max_row + 1):
                row_data = {
                    header: clean_text(_get_cell_value(ws, merged_map, excel_row, idx))
                    for idx, header in enumerate(headers, start=1)
                }
                # Bỏ qua dòng hoàn toàn trống
                if all(clean_text(v) == "" for v in row_data.values()):
                    continue

                if group_rows <= 1:
                    # Mỗi dòng = 1 chunk riêng
                    images = images_by_row.get(excel_row, [])
                    chunks.append({
                        "chunk_id":       f"{file_name}_{sheet}_row_{excel_row}",
                        "file_name":      file_name,
                        "source":         "excel",
                        "sheet":          sheet,
                        "excel_row":      excel_row,
                        "chunk_type":     "excel_row",
                        "data":           row_data,
                        "images":         images,
                        "embedding_text": _build_excel_row_embedding(sheet, row_data, images),
                    })
                else:
                    # Gom nhiều dòng thành 1 chunk (GROUP_ROWS)
                    pending.append({"excel_row": excel_row, "data": row_data})
                    if len(pending) >= group_rows:
                        start_r = pending[0]["excel_row"]
                        end_r   = pending[-1]["excel_row"]
                        images  = _collect_images_for_row_group(images_by_row, start_r, end_r)
                        chunks.append({
                            "chunk_id":        f"{file_name}_{sheet}_rows_{start_r}_{end_r}",
                            "file_name":       file_name,
                            "source":          "excel",
                            "sheet":           sheet,
                            "excel_row_start": start_r,
                            "excel_row_end":   end_r,
                            "chunk_type":      "excel_row_group",
                            "rows":            pending,
                            "images":          images,
                            "embedding_text":  _build_excel_group_embedding(sheet, pending, images),
                        })
                        pending = []

            # Flush nhóm cuối nếu còn sót
            if group_rows > 1 and pending:
                start_r = pending[0]["excel_row"]
                end_r   = pending[-1]["excel_row"]
                images  = _collect_images_for_row_group(images_by_row, start_r, end_r)
                chunks.append({
                    "chunk_id":        f"{file_name}_{sheet}_rows_{start_r}_{end_r}",
                    "file_name":       file_name,
                    "source":          "excel",
                    "sheet":           sheet,
                    "excel_row_start": start_r,
                    "excel_row_end":   end_r,
                    "chunk_type":      "excel_row_group",
                    "rows":            pending,
                    "images":          images,
                    "embedding_text":  _build_excel_group_embedding(sheet, pending, images),
                })
    finally:
        wb.close()

    return chunks


# ======================================================================
# ██████╗  MODULE 3: DOCUMENT PROCESSOR
# ======================================================================
# Nhận danh sách chunks (từ module PDF hoặc Excel) và chuẩn bị để gửi AI:
#   1. chunk_to_parts() : chuyển 1 chunk → [text_str, PIL.Image, ...]
#   2. build_batches()  : gom nhiều chunk thành batches theo 3 giới hạn:
#                         - số chunk / batch
#                         - số ký tự text / batch
#                         - số ảnh / batch
# Không import bất kỳ thư viện AI nào — hoàn toàn độc lập.
# ======================================================================

def _load_image_safely(image_path: str) -> Image.Image | None:
    """
    Load ảnh từ đĩa và resize về kích thước tối đa IMAGE_THUMBNAIL_SIZE.
    Dùng copy() để tránh giữ file handle mở → tránh lỗi khi file bị xóa sau.
    Trả None nếu file không tồn tại hoặc lỗi.
    """
    if not image_path or not os.path.exists(image_path):
        warnings.warn(f"Không thấy ảnh: {image_path}")
        return None
    try:
        with Image.open(image_path) as img:
            img_copy = img.copy()
        img_copy.thumbnail((IMAGE_THUMBNAIL_SIZE, IMAGE_THUMBNAIL_SIZE))
        return img_copy
    except Exception as e:
        warnings.warn(f"Không mở được ảnh {image_path}: {e}")
        return None


def chunk_to_parts(chunk: dict) -> tuple[list[Any], int, int]:
    """
    Chuyển 1 chunk dict thành parts để gửi lên AI.

    Trả về tuple:
        parts       : list[str | PIL.Image] — nội dung chunk
        text_chars  : số ký tự text (dùng để chia batch)
        image_count : số ảnh (dùng để chia batch)

    Hỗ trợ các chunk_type:
        "text"             — text từ PDF
        "page_scan_ocr"    — text OCR từ trang scan
        "scan_page_no_ocr" — trang scan không có OCR
        "table"            — bảng từ PDF
        "image"            — ảnh nhúng trong PDF
        "excel_row"        — dòng Excel
        "excel_row_group"  — nhóm dòng Excel
        "multimodal"       — chunk cũ (backward compat)
    """
    page       = chunk.get("page", "?")
    chunk_type = chunk.get("chunk_type", "")
    parts: list[Any] = []
    text_chars = 0
    image_count = 0

    # --- Ảnh nhúng PDF ---
    if chunk_type == "image":
        context_text = clean_text(chunk.get("embedding_text", ""))
        if not context_text:
            temp = [f"[Page {page}] [Image]"]
            for field, label in [
                ("caption", "Caption"),
                ("ai_description", "Mô tả"),
                ("labels_in_image", "Ký hiệu"),
                ("image_text_ocr", "OCR"),
            ]:
                if chunk.get(field):
                    temp.append(f"{label}: {chunk[field]}")
            if chunk.get("context_before"):
                temp.append(f"Ngữ cảnh trước: {chunk['context_before'][-300:]}")
            if chunk.get("context_after"):
                temp.append(f"Ngữ cảnh sau: {chunk['context_after'][:300]}")
            context_text = " | ".join(temp)

        if context_text:
            parts.append(context_text)
            text_chars += len(context_text)

        img = _load_image_safely(chunk.get("image_path", ""))
        if img:
            parts.append(img)
            image_count += 1

    # --- Text thường / trang scan OCR / trang scan không OCR ---
    elif chunk_type in {"text", "page_scan_ocr", "scan_page_no_ocr", "multimodal"}:
        if chunk.get("is_caption", False):
            return [], 0, 0  # Bỏ qua chunk là caption (đã được gắn vào ảnh)

        text = clean_text(chunk.get("text", "")) or clean_text(chunk.get("embedding_text", ""))
        if text:
            label_map = {
                "page_scan_ocr":    "[Scan OCR]",
                "scan_page_no_ocr": "[Scan Page No OCR]",
                "multimodal":       "[Text]",
            }
            label = label_map.get(chunk_type, "[Text]")
            source = chunk.get("file_name", "")
            out = f"[Page {page}] {label}"
            if source:
                out = f"Source: {source} | {out}"
            out += f"\n{text}"
            parts.append(out)
            text_chars += len(out)

        # Tuỳ chọn gửi ảnh scan kèm theo text OCR
        if SEND_SCAN_PAGE_IMAGES and chunk_type in {"page_scan_ocr", "scan_page_no_ocr"}:
            img = _load_image_safely(chunk.get("image_path", ""))
            if img:
                parts.append(img)
                image_count += 1

        # Xử lý ảnh nhúng trong chunk kiểu multimodal (backward compat)
        if chunk_type == "multimodal":
            for img_info in chunk.get("images", []):
                img_path = img_info.get("image_path")
                if img_path:
                    img = _load_image_safely(img_path)
                    if img:
                        parts.append(img)
                        image_count += 1

    # --- Bảng PDF ---
    elif chunk_type == "table":
        headers = chunk.get("headers", [])
        rows    = chunk.get("rows", [])
        if rows:
            table_text = (
                f"[Page {page}] [Table]\n"
                f"Headers: {', '.join(map(str, headers))}\n"
                f"Rows:\n{compact_json_rows(rows, limit=40)}"
            )
            parts.append(table_text)
            text_chars += len(table_text)

    # --- Dòng Excel / nhóm dòng Excel ---
    elif chunk_type in {"excel_row", "excel_row_group"}:
        sheet = chunk.get("sheet", "")
        emb   = clean_text(chunk.get("embedding_text", ""))

        if not emb:
            if chunk_type == "excel_row":
                row_id   = chunk.get("excel_row", "")
                row_data = chunk.get("data", {})
                emb = (
                    f"[Sheet: {sheet}] [Excel row {row_id}]\n"
                    f"{json.dumps(row_data, ensure_ascii=False, separators=(',', ':'))}"
                )
            else:
                start = chunk.get("excel_row_start", "")
                end   = chunk.get("excel_row_end", "")
                rows  = chunk.get("rows", [])
                emb = (
                    f"[Sheet: {sheet}] [Excel rows {start}-{end}]\n"
                    f"{compact_json_rows(rows, limit=20)}"
                )

        parts.append(emb)
        text_chars += len(emb)

        for img_path in chunk.get("images", []):
            img = _load_image_safely(img_path)
            if img:
                parts.append(img)
                image_count += 1

    return parts, text_chars, image_count


def build_batches(chunks: list[dict]) -> list[list[Any]]:
    """
    Chia danh sách chunks thành các batches để gửi lên AI.
    Giữ nguyên thứ tự. Mỗi batch không vượt quá 3 giới hạn:
        MAX_CHUNKS_PER_BATCH     : số chunk / batch
        MAX_TEXT_CHARS_PER_BATCH : tổng ký tự text / batch
        MAX_IMAGES_PER_BATCH     : số ảnh / batch
    """
    batches: list[list[Any]] = []
    current_parts: list[Any] = []
    current_chunk_count = 0
    current_text_chars  = 0
    current_images      = 0
    skipped = 0

    for chunk in chunks:
        parts, text_chars, image_count = chunk_to_parts(chunk)

        if not parts:
            skipped += 1
            continue

        would_exceed = (
            current_chunk_count + 1       > MAX_CHUNKS_PER_BATCH
            or current_text_chars + text_chars > MAX_TEXT_CHARS_PER_BATCH
            or current_images + image_count    > MAX_IMAGES_PER_BATCH
        )

        if current_parts and would_exceed:
            batches.append(current_parts)
            current_parts       = []
            current_chunk_count = 0
            current_text_chars  = 0
            current_images      = 0

        current_parts.extend(parts)
        current_chunk_count += 1
        current_text_chars  += text_chars
        current_images      += image_count

    if current_parts:
        batches.append(current_parts)

    print(f"  Chunks đã load: {len(chunks)} | Batches: {len(batches)} | Skipped: {skipped}")
    return batches


# ======================================================================
# ██████╗  MODULE 4: GEMINI READER (Tóm tắt + Sinh câu hỏi)
# ======================================================================
# Nhận danh sách batches (parts) và thực hiện 2 giai đoạn:
#
#   GIAI ĐOẠN 1 — Tóm tắt:
#       Gửi từng batch lên Gemini → nhận summary text
#       → Merge các summary lại (đệ quy nếu quá dài)
#       → final_summary: bản tri thức gọn của toàn tài liệu
#
#   GIAI ĐOẠN 2 — Sinh câu hỏi:
#       Gửi final_summary lên Gemini với schema JSON câu hỏi
#       → Nhận JSON chứa trac_nghiem / dung_sai / tu_luan
# ======================================================================

# --- Prompts ---

def _batch_summary_prompt(batch_index: int, total_batches: int) -> str:
    """
    Prompt dùng để tóm tắt 1 batch nội dung tài liệu.
    Yêu cầu AI rút ra tri thức quan trọng, giữ thuật ngữ,
    liên kết hình ảnh với ngữ cảnh.
    """
    return f"""
Bạn đang đọc batch {batch_index}/{total_batches} của tài liệu đã được chunk hóa.

Nhiệm vụ:
1. Rút ra tri thức quan trọng trong batch này.
2. Giữ lại thuật ngữ, định nghĩa, quy trình, công thức, bảng, ví dụ, điều kiện.
3. Nếu có hình ảnh, liên kết hình với caption/ngữ cảnh/ký hiệu.
4. Không bịa ngoài tài liệu.
5. Viết ngắn gọn nhưng đủ ý để dùng tạo câu hỏi.

Trả về theo cấu trúc:

## Chủ đề trong batch
...

## Tri thức quan trọng
...

## Chi tiết có thể dùng để ra câu hỏi
...

## Hình ảnh/bảng đáng chú ý
...
"""


def _final_summary_prompt(level: int = 1) -> str:
    """
    Prompt dùng để merge nhiều summary thành 1 summary ngắn hơn.
    Dùng trong quá trình merge đệ quy.
    """
    return f"""
Bạn đang nhận các bản tóm tắt trung gian của cùng một tài liệu (bước merge cấp {level}).

Nhiệm vụ:
1. Hợp nhất thành bản tóm tắt gọn hơn.
2. Loại trùng lặp.
3. Giữ lại tri thức có thể dùng để tạo câu hỏi.
4. Không thêm kiến thức ngoài tài liệu.
5. Nếu có mâu thuẫn hoặc thiếu dữ liệu, ghi rõ.

Trả về:

## Tóm tắt tài liệu
...

## Chủ đề chính
...

## Các ý quan trọng
...

## Các phần nên dùng để tạo câu hỏi
...
"""


def _question_generation_prompt(
    subject: str,
    topic: str,
    grade_level: str,
    num_trac_nghiem: int,
    num_dung_sai: int,
    num_tu_luan: int,
) -> str:
    """
    Prompt sinh câu hỏi từ final summary.
    Trả về JSON duy nhất theo schema quizzes cố định.
    Muốn thêm dạng câu hỏi mới → thêm vào schema ở đây.
    """
    return f"""
Bạn là chuyên gia xây dựng ngân hàng câu hỏi giáo dục.

Thông tin:
- Môn học: {subject or "Tự nhận diện từ tài liệu"}
- Chủ đề: {topic or "Tự nhận diện từ tài liệu"}
- Khối lớp: {grade_level or "Tự nhận diện"}
- Số câu trắc nghiệm: {num_trac_nghiem}
- Số câu đúng/sai: {num_dung_sai}
- Số câu tự luận: {num_tu_luan}

Yêu cầu:
1. Chỉ dùng tri thức có trong tài liệu.
2. Không bịa số liệu, tên riêng, định nghĩa.
3. Câu hỏi rõ ràng, có đáp án. Trắc nghiệm có 4 lựa chọn A/B/C/D.
4. Đúng/sai: một đoạn nhận định + danh sách mệnh đề.
5. Tự luận: gợi ý đáp án hoặc rubric ngắn.
6. Trả về đúng JSON hợp lệ, không thêm gì ngoài JSON.
7. Tuân thủ quy tắc ngôn ngữ: Tiếng Anh nếu tài liệu là môn Tiếng Anh, còn lại dùng Tiếng Việt.

Schema bắt buộc:
{{
  "quizzes": [
    {{
      "loai": "trac_nghiem",
      "cau_hoi": "string",
      "lua_chon": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "dap_an": "A|B|C|D",
      "giai_thich": "string"
    }},
    {{
      "loai": "dung_sai",
      "ngu_lieu": "string",
      "danh_sach_cau_hoi": [
        {{"cau_hoi_con": "string", "tra_loi": "Đúng|Sai", "giai_thich": "string"}}
      ]
    }},
    {{
      "loai": "tu_luan",
      "cau_hoi": "string",
      "huong_dan_giai": "string",
      "cac_y_chinh": ["string"]
    }}
  ]
}}

Số lượng bắt buộc: {num_trac_nghiem} trac_nghiem, {num_dung_sai} dung_sai, {num_tu_luan} tu_luan.
"""


# --- Gọi Gemini API ---

def _build_gemini_config(system_instruction: str | None):
    """
    Tạo GenerateContentConfig với system_instruction nếu SDK hỗ trợ.
    Fallback về None nếu SDK cũ không có types.GenerateContentConfig.
    """
    if not system_instruction:
        return None
    try:
        from google.genai import types
        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        )
    except Exception:
        return None


def _call_gemini(
    contents: list[Any],
    retries: int = GEMINI_RETRIES,
) -> str:
    """
    Gọi Gemini API với retry + exponential backoff.
    Backoff: 2s → 4s → 8s → ...

    Tham số:
        contents : list các phần tử gửi lên (str, PIL.Image, ...)
        retries  : số lần thử lại khi lỗi

    Raise exception cuối cùng nếu hết retry.
    """
    config       = _build_gemini_config(SYSTEM_INSTRUCTION)
    final_contents = contents

    # Fallback: nếu SDK không hỗ trợ GenerateContentConfig,
    # nhét system instruction vào đầu contents
    if SYSTEM_INSTRUCTION and config is None:
        final_contents = [SYSTEM_INSTRUCTION] + contents

    client     = get_gemini_client()
    last_error = None

    for attempt in range(retries):
        try:
            if config is not None:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=final_contents,
                    config=config,
                )
            else:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=final_contents,
                )
            return response.text or ""

        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                sleep_s = GEMINI_BACKOFF_BASE * (2 ** attempt)
                warnings.warn(
                    f"Gemini lỗi lần {attempt + 1}/{retries}: {e}. "
                    f"Thử lại sau {sleep_s:.1f}s."
                )
                time.sleep(sleep_s)
            else:
                warnings.warn(f"Gemini thất bại sau {retries} lần.")

    raise last_error


# --- Tóm tắt có cache ---

def _load_summary_cache(path: str, source_key: str) -> dict:
    """
    Đọc cache tóm tắt từ file JSON.
    Cache bị bỏ qua nếu: file không tồn tại, source khác, file corrupt.
    """
    if not os.path.exists(path):
        return {"source": source_key, "summaries": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("source") != source_key:
            warnings.warn("Cache không khớp nguồn hiện tại. Tạo cache mới.")
            return {"source": source_key, "summaries": {}}
        cache.setdefault("summaries", {})
        return cache
    except Exception as e:
        warnings.warn(f"Không đọc được cache: {e}. Tạo mới.")
        return {"source": source_key, "summaries": {}}


def _save_summary_cache(path: str, cache: dict) -> None:
    """
    Ghi cache bằng atomic write: ghi file .tmp rồi rename.
    Tránh corrupt khi crash giữa chừng.
    """
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _summarize_batches(batches: list[list[Any]], source_key: str) -> list[str]:
    """
    Tóm tắt từng batch, có cache để resume nếu crash giữa chừng.
    Cache được lưu sau mỗi batch thành công.
    """
    cache         = _load_summary_cache(SUMMARY_CACHE_PATH, source_key)
    summaries_map = cache.get("summaries", {})
    total         = len(batches)

    for i, batch_parts in enumerate(batches, start=1):
        key = str(i)
        if key in summaries_map and clean_text(summaries_map[key]):
            print(f"  Batch {i}/{total}: dùng summary cache.")
            continue

        print(f"  Đang tóm tắt batch {i}/{total}...")
        contents = [_batch_summary_prompt(i, total), *batch_parts]
        summary  = _call_gemini(contents)

        summaries_map[key]          = summary
        cache["summaries"]          = summaries_map
        cache["updated_at_unix"]    = int(time.time())
        _save_summary_cache(SUMMARY_CACHE_PATH, cache)

    summaries = []
    for i in range(1, total + 1):
        s = summaries_map.get(str(i), "")
        if not clean_text(s):
            raise RuntimeError(f"Thiếu summary batch {i}. Cache có thể bị lỗi.")
        summaries.append(s)

    return summaries


def _split_texts_for_merge(texts: list[str], max_chars: int) -> list[list[str]]:
    """Chia danh sách summaries thành nhóm không vượt max_chars mỗi nhóm."""
    groups: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for text in texts:
        text_len = len(text)
        if current and current_len + text_len > max_chars:
            groups.append(current)
            current = []
            current_len = 0
        current.append(text)
        current_len += text_len
    if current:
        groups.append(current)
    return groups


def _merge_summaries_recursive(summaries: list[str], level: int = 1) -> str:
    """
    Merge nhiều summaries thành 1 summary cuối cùng (đệ quy).
    Nếu tổng ký tự <= MAX_SUMMARY_CHARS_PER_MERGE → merge 1 lần.
    Nếu vượt → chia nhóm, merge từng nhóm, rồi merge lại cấp tiếp theo.
    """
    if not summaries:
        return ""
    if len(summaries) == 1:
        return summaries[0]

    total_chars = sum(len(s) for s in summaries)

    if total_chars <= MAX_SUMMARY_CHARS_PER_MERGE:
        print(f"  Merge level {level}: {len(summaries)} summaries, {total_chars} ký tự.")
        joined = "\n\n".join(
            f"===== SUMMARY {i+1} =====\n{s}"
            for i, s in enumerate(summaries)
        )
        return _call_gemini([_final_summary_prompt(level), joined])

    groups = _split_texts_for_merge(summaries, MAX_SUMMARY_CHARS_PER_MERGE)
    print(f"  Merge level {level}: {len(summaries)} summaries → {len(groups)} nhóm.")

    merged_groups = []
    for idx, group in enumerate(groups, start=1):
        print(f"    Merge nhóm {idx}/{len(groups)}...")
        joined = "\n\n".join(
            f"===== SUMMARY {i+1} IN GROUP {idx} =====\n{s}"
            for i, s in enumerate(group)
        )
        merged_groups.append(_call_gemini([_final_summary_prompt(level), joined]))

    return _merge_summaries_recursive(merged_groups, level=level + 1)


# ======================================================================
# ██████╗  GIAO DIỆN WEB (HTML)
# ======================================================================
# Trả về trang HTML đơn giản để người dùng upload file và sinh quiz.
# Hỗ trợ: chọn nhiều file PDF + Excel, xóa từng file, nhập văn bản thô.
# ======================================================================

@app.get("/", response_class=HTMLResponse)
async def main_interface():
    """Trang chủ: giao diện web để tải file và cấu hình sinh quiz."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>AI Quiz Generator — Đa Nguồn</title>
        <style>
            body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; margin: 0; padding: 20px; color: #333; }
            .container { max-width: 820px; margin: 0 auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.07); }
            h2 { color: #2c3e50; text-align: center; margin-bottom: 25px; }
            .form-group { margin-bottom: 15px; }
            label { display: block; font-weight: 600; margin-bottom: 5px; color: #4a5568; }
            input[type="text"], input[type="number"], textarea { width: 100%; padding: 10px; border: 1px solid #cbd5e0; border-radius: 6px; box-sizing: border-box; }
            textarea { height: 80px; resize: vertical; }
            .row { display: flex; gap: 15px; }
            .row .form-group { flex: 1; }
            /* Upload box */
            .upload-box { border: 2px dashed #3182ce; padding: 30px; text-align: center; background: #ebf8ff; border-radius: 8px; cursor: pointer; font-weight: 500; color: #2b6cb0; margin-bottom: 15px; transition: 0.2s; }
            .upload-box:hover { background: #bee3f8; }
            /* Danh sách file */
            .file-list { margin: 15px 0; background: #f7fafc; padding: 10px; border-radius: 6px; border: 1px solid #e2e8f0; }
            .file-item { display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; background: white; border: 1px solid #edf2f7; border-radius: 4px; margin-bottom: 5px; }
            .file-name { font-size: 14px; color: #2d3748; }
            .file-type { font-size: 11px; color: #888; margin-left: 8px; }
            .btn-delete { background: #e53e3e; color: white; border: none; padding: 4px 10px; border-radius: 4px; cursor: pointer; font-size: 12px; font-weight: bold; }
            .btn-delete:hover { background: #c53030; }
            /* Nút submit */
            .btn-submit { display: block; width: 100%; background: #38a169; color: white; border: none; padding: 12px; font-size: 16px; font-weight: bold; border-radius: 6px; cursor: pointer; margin-top: 20px; transition: 0.2s; }
            .btn-submit:hover { background: #2f855a; }
            .btn-submit:disabled { background: #a0aec0; cursor: not-allowed; }
            /* Kết quả */
            .result-box { margin-top: 25px; padding: 15px; background: #1a202c; color: #a0aec0; border-radius: 8px; overflow-x: auto; max-height: 500px; display: none; }
            pre { margin: 0; font-family: 'Courier New', monospace; color: #63b3ed; white-space: pre-wrap; word-wrap: break-word; }
            /* Badge loại file */
            .badge-pdf  { background: #fed7d7; color: #c53030; padding: 2px 7px; border-radius: 10px; font-size: 11px; }
            .badge-xlsx { background: #c6f6d5; color: #276749; padding: 2px 7px; border-radius: 10px; font-size: 11px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>🚀 Hệ Thống Tạo Đề Thi AI — Đa Nguồn (PDF + Excel)</h2>

            <div class="upload-box" id="dropZone">
                📂 Bấm vào đây hoặc kéo thả nhiều file <strong>PDF / Excel (.xlsx)</strong>
            </div>
            <input type="file" id="fileInput" multiple accept=".pdf,.xlsx,.xls" style="display:none">

            <div class="file-list" id="fileListContainer" style="display:none;">
                <label>📚 Danh sách file đã chọn:</label>
                <div id="fileItems"></div>
            </div>

            <div class="form-group">
                <label>📝 Văn bản bổ sung (nếu có):</label>
                <textarea id="rawText" placeholder="Nhập thêm nội dung kiến thức viết tay..."></textarea>
            </div>

            <div class="row">
                <div class="form-group"><label>📘 Môn học:</label><input type="text" id="subject" value="Tin học"></div>
                <div class="form-group"><label>🏫 Khối lớp:</label><input type="text" id="gradeLevel" value="12"></div>
                <div class="form-group"><label>📌 Chủ đề:</label><input type="text" id="topic" value="Mạng máy tính"></div>
            </div>

            <div class="row">
                <div class="form-group"><label>❓ Số câu Trắc nghiệm:</label><input type="number" id="numTracNghiem" value="2" min="0"></div>
                <div class="form-group"><label>✔️ Số câu Đúng/Sai:</label><input type="number" id="numDungSai" value="1" min="0"></div>
                <div class="form-group"><label>✍️ Số câu Tự luận:</label><input type="number" id="numTuLuan" value="1" min="0"></div>
            </div>

            <button class="btn-submit" id="submitBtn">🔥 Bóc Tách & Sinh Quiz</button>

            <div class="result-box" id="resultBox">
                <h3 style="color: #48bb78; margin-top:0;">✨ Kết quả từ AI:</h3>
                <pre id="outputCode"></pre>
            </div>
        </div>

        <script>
            const dropZone  = document.getElementById('dropZone');
            const fileInput = document.getElementById('fileInput');
            const fileListContainer = document.getElementById('fileListContainer');
            const fileItems = document.getElementById('fileItems');
            const submitBtn = document.getElementById('submitBtn');
            const resultBox = document.getElementById('resultBox');
            const outputCode= document.getElementById('outputCode');

            // Mảng lưu các file đã chọn (cộng dồn khi chọn thêm)
            let selectedFiles = [];

            dropZone.addEventListener('click', () => fileInput.click());
            fileInput.addEventListener('change', e => {
                addFiles(e.target.files);
                fileInput.value = '';
            });

            // Drag-and-drop
            dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.style.background = '#bee3f8'; });
            dropZone.addEventListener('dragleave', () => { dropZone.style.background = ''; });
            dropZone.addEventListener('drop', e => {
                e.preventDefault();
                dropZone.style.background = '';
                addFiles(e.dataTransfer.files);
            });

            function addFiles(files) {
                for (let f of files) {
                    const ext = f.name.split('.').pop().toLowerCase();
                    if (!['pdf','xlsx','xls'].includes(ext)) continue;
                    if (!selectedFiles.some(x => x.name === f.name && x.size === f.size)) {
                        selectedFiles.push(f);
                    }
                }
                renderFileList();
            }

            function renderFileList() {
                fileItems.innerHTML = '';
                selectedFiles.forEach((f, i) => {
                    const ext = f.name.split('.').pop().toLowerCase();
                    const badge = (ext === 'pdf')
                        ? '<span class="badge-pdf">PDF</span>'
                        : '<span class="badge-xlsx">Excel</span>';
                    const item = document.createElement('div');
                    item.className = 'file-item';
                    item.innerHTML = `
                        <span class="file-name">${badge} ${f.name}
                          <span class="file-type">(${(f.size/1024).toFixed(1)} KB)</span>
                        </span>
                        <button class="btn-delete" onclick="removeFile(${i})">✕ Xóa</button>`;
                    fileItems.appendChild(item);
                });
                fileListContainer.style.display = selectedFiles.length ? 'block' : 'none';
            }

            function removeFile(index) {
                selectedFiles.splice(index, 1);
                renderFileList();
            }

            submitBtn.addEventListener('click', async () => {
                const rawText = document.getElementById('rawText').value.trim();
                if (selectedFiles.length === 0 && !rawText) {
                    alert('Vui lòng chọn ít nhất 1 file PDF/Excel hoặc nhập văn bản!');
                    return;
                }

                submitBtn.disabled = true;
                submitBtn.textContent = '⏳ Đang xử lý...';
                resultBox.style.display = 'none';

                const formData = new FormData();
                selectedFiles.forEach(f => formData.append('files', f));
                formData.append('raw_text',       rawText);
                formData.append('subject',         document.getElementById('subject').value);
                formData.append('grade_level',     document.getElementById('gradeLevel').value);
                formData.append('topic',           document.getElementById('topic').value);
                formData.append('num_trac_nghiem', document.getElementById('numTracNghiem').value);
                formData.append('num_dung_sai',    document.getElementById('numDungSai').value);
                formData.append('num_tu_luan',     document.getElementById('numTuLuan').value);

                try {
                    const res  = await fetch('/generate', { method: 'POST', body: formData });
                    const data = await res.json();
                    resultBox.style.display = 'block';
                    outputCode.textContent = JSON.stringify(data, null, 2);
                } catch (err) {
                    alert('Lỗi kết nối: ' + err.message);
                } finally {
                    submitBtn.disabled = false;
                    submitBtn.textContent = '🔥 Bóc Tách & Sinh Quiz';
                }
            });
        </script>
    </body>
    </html>
    """


# ======================================================================
# ██████╗  ENDPOINT /generate — XỬ LÝ BACKEND CHÍNH
# ======================================================================
# Luồng xử lý đầy đủ:
#   1. Nhận file(s) PDF / Excel + thông số từ form
#   2. Bóc tách từng file → chunks (gọi module PDF hoặc Excel tương ứng)
#   3. Thêm chunk văn bản thô (nếu có)
#   4. Ghi JSONL ra đĩa (để debug / tái dùng sau)
#   5. Chia chunks thành batches (module document_processor)
#   6. Tóm tắt từng batch bằng Gemini (có cache)
#   7. Merge summaries → final summary
#   8. Sinh Quiz JSON từ final summary
#   9. Trả về JSON cho client
# ======================================================================

@app.post("/generate", summary="Bóc tách file PDF/Excel và sinh câu hỏi Quiz")
async def generate_quiz(
    files:           Optional[List[UploadFile]] = File(None),
    raw_text:        Optional[str]  = Form(None),
    subject:         str            = Form(""),
    grade_level:     str            = Form(""),
    topic:           str            = Form(""),
    num_trac_nghiem: int            = Form(2),
    num_dung_sai:    int            = Form(1),
    num_tu_luan:     int            = Form(1),
):
    try:
        # ── Kiểm tra đầu vào ──────────────────────────────────────────
        has_files = files and len(files) > 0 and files[0].filename != ""
        has_text  = raw_text and raw_text.strip()
        if not has_files and not has_text:
            raise HTTPException(status_code=400, detail="Thiếu dữ liệu đầu vào (file hoặc văn bản).")

        all_chunks: list[dict] = []
        pdf_count   = 0
        excel_count = 0

        # ── BƯỚC 1: Bóc tách từng file ────────────────────────────────
        if has_files:
            for file in files:
                fname = file.filename.lower()
                if not (fname.endswith(".pdf") or fname.endswith(".xlsx") or fname.endswith(".xls")):
                    print(f"  Bỏ qua file không hỗ trợ: {file.filename}")
                    continue

                file_bytes = await file.read()

                if fname.endswith(".pdf"):
                    # --- Bóc tách PDF (module 1) ---
                    print(f"[PDF] Bóc tách: {file.filename}")
                    chunks = pdf_bytes_to_chunks(file_bytes, file.filename, OUTPUT_DIR)
                    all_chunks.extend(chunks)
                    pdf_count += 1

                else:
                    # --- Bóc tách Excel (module 2) ---
                    print(f"[Excel] Bóc tách: {file.filename}")
                    chunks = excel_bytes_to_chunks(file_bytes, file.filename, OUTPUT_DIR)
                    all_chunks.extend(chunks)
                    excel_count += 1

        # ── BƯỚC 2: Thêm văn bản thô (nếu có) ───────────────────────
        if has_text:
            all_chunks.append({
                "chunk_id":       f"manual_text_{len(all_chunks)+1}",
                "file_name":      "manual_input",
                "page":           1,
                "chunk_type":     "text",
                "text":           raw_text.strip(),
                "images":         [],
                "embedding_text": raw_text.strip(),
            })

        if not all_chunks:
            raise HTTPException(status_code=400, detail="Không bóc tách được nội dung nào từ file.")

        print(f"\nTổng chunks: {len(all_chunks)} (PDF: {pdf_count} file, Excel: {excel_count} file)")

        # ── BƯỚC 3: Ghi JSONL ra đĩa (để debug / dùng lại) ──────────
        with open(JSONL_OUTPUT, "w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(safe_json_dumps(chunk) + "\n")
        print(f"Đã lưu JSONL → {JSONL_OUTPUT}")

        # ── BƯỚC 4: Chia chunks thành batches (module 3) ─────────────
        batches = build_batches(all_chunks)
        if not batches:
            raise HTTPException(status_code=400, detail="Không có nội dung hợp lệ để gửi AI.")

        # ── BƯỚC 5: Tóm tắt từng batch bằng Gemini (module 4) ───────
        # source_key dùng để khớp cache theo danh sách tên file
        source_key = "|".join(sorted(c.get("file_name", "") for c in all_chunks[:5]))
        summaries  = _summarize_batches(batches, source_key)

        # ── BƯỚC 6: Merge summaries → final summary ───────────────────
        print("Đang merge summaries...")
        final_summary = _merge_summaries_recursive(summaries)

        # ── BƯỚC 7: Sinh câu hỏi Quiz từ final summary ───────────────
        print("Đang sinh câu hỏi...")
        quiz_prompt = _question_generation_prompt(
            subject=subject,
            topic=topic,
            grade_level=grade_level,
            num_trac_nghiem=num_trac_nghiem,
            num_dung_sai=num_dung_sai,
            num_tu_luan=num_tu_luan,
        )
        raw_quiz  = _call_gemini([quiz_prompt, final_summary])
        quiz_data = extract_json_from_text(raw_quiz)

        if quiz_data is None:
            # Trả về raw text nếu không parse được JSON
            quiz_data = {"raw_response": raw_quiz}

        # ── BƯỚC 8: Trả kết quả cho client ───────────────────────────
        return {
            "status": "success",
            "message": (
                f"Đã bóc tách {pdf_count} file PDF và {excel_count} file Excel. "
                f"Tổng {len(all_chunks)} chunks → {len(batches)} batches. "
                f"JSONL lưu tại: {JSONL_OUTPUT}"
            ),
            "stats": {
                "total_chunks":  len(all_chunks),
                "total_batches": len(batches),
                "pdf_files":     pdf_count,
                "excel_files":   excel_count,
            },
            "quiz_data": quiz_data,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ======================================================================
# ██████╗  KHỞI ĐỘNG SERVER
# ======================================================================

if __name__ == "__main__":
    import uvicorn
    # Chạy server local: http://127.0.0.1:8000
    # Mở trình duyệt tại địa chỉ trên để dùng giao diện web
    uvicorn.run(app, host="127.0.0.1", port=8000)