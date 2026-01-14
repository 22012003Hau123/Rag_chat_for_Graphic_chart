"""Xử lý file PDF sử dụng Mistral AI OCR (hoặc pypdf fallback)."""

import base64
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any

try:
    import requests
except ImportError:
    requests = None

try:
    from pypdf import PdfReader, PdfWriter
except ImportError:
    PdfReader = None
    PdfWriter = None

# Maximum pages per Mistral OCR request (API limit is 8)
MISTRAL_MAX_PAGES = 8


def _split_pdf_to_chunks(file_path: Path, max_pages: int = MISTRAL_MAX_PAGES) -> List[bytes]:
    """
    Split a PDF into chunks of max_pages each.
    
    Args:
        file_path: Path to the PDF file
        max_pages: Maximum pages per chunk (default: 8 for Mistral)
    
    Returns:
        List of PDF bytes for each chunk
    """
    if not PdfReader or not PdfWriter:
        print("[PDF] pypdf not available for splitting")
        return []
    
    try:
        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)
        
        if total_pages <= max_pages:
            # No need to split, return original
            with open(file_path, 'rb') as f:
                return [f.read()]
        
        print(f"[PDF] Splitting {total_pages} pages into chunks of {max_pages}...")
        chunks = []
        
        for start_page in range(0, total_pages, max_pages):
            end_page = min(start_page + max_pages, total_pages)
            
            writer = PdfWriter()
            for page_num in range(start_page, end_page):
                writer.add_page(reader.pages[page_num])
            
            # Write to bytes
            import io
            output = io.BytesIO()
            writer.write(output)
            chunk_bytes = output.getvalue()
            chunks.append(chunk_bytes)
            
            print(f"[PDF]   Chunk {len(chunks)}: pages {start_page + 1}-{end_page}")
        
        print(f"[PDF] ✓ Created {len(chunks)} chunks")
        return chunks
        
    except Exception as e:
        print(f"[PDF] Error splitting PDF: {e}")
        return []


def _pdf_to_base64(file_path: Path) -> Optional[str]:
    """Convert PDF file sang base64 string."""
    try:
        with open(file_path, "rb") as f:
            pdf_bytes = f.read()
            return base64.b64encode(pdf_bytes).decode("utf-8")
    except Exception as e:
        print(f"[PDF] Error encoding {file_path.name} to base64: {e}")
        return None


def _extract_mistral_content(
    ocr_response: Dict[str, Any],
    image_server_base_url: Optional[str] = None,
    project_path: Optional[str] = None,
    pdf_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract content từ Mistral OCR response.
    
    Args:
        ocr_response: Response từ Mistral OCR API
        image_server_base_url: Base URL của image server (e.g. "http://localhost:1200")
        project_path: Đường dẫn project trong data/ (e.g. "process auchan")
        pdf_filename: Tên file PDF (để tạo tên thư mục images)
    
    Returns:
        Dict với keys: 'text', 'images', 'annotations'
    """
    result = {
        "text": "",
        "images": [],
        "annotations": None,
    }
    
    # Extract markdown text từ tất cả pages
    pages = ocr_response.get("pages", [])
    markdown_parts = []
    image_annotations_map = {}  # Map image ID -> annotation để inject vào text
    tables_map = {}  # Map table ID -> content để inject vào text
    
    # First pass: collect all tables from all pages
    for page in pages:
        tables = page.get("tables", [])
        for tbl in tables:
            tbl_id = tbl.get("id")  # e.g. "tbl-0.md"
            tbl_content = tbl.get("content", "")
            if tbl_id and tbl_content:
                tables_map[tbl_id] = tbl_content
                print(f"[DEBUG] Found table {tbl_id}: {len(tbl_content)} chars")
    
    for page in pages:
        # Main markdown content
        page_markdown = page.get("markdown", "")
        if page_markdown:
            markdown_parts.append(f"## Page {page.get('index', 0) + 1}\n\n{page_markdown}")
        
        # Header và footer nếu có
        header = page.get("header")
        footer = page.get("footer")
        if header:
            markdown_parts.append(f"**Header:** {header}")
        if footer:
            markdown_parts.append(f"**Footer:** {footer}")
        
        # Extract images info including bbox annotations
        images = page.get("images", [])
        if images:
            for img in images:
                img_id = img.get("id")  # e.g. "img-0.jpeg"
                bbox_annotation = img.get("image_annotation")
                
                if bbox_annotation:
                    print(f"[DEBUG] Found bbox annotation for {img_id}: {str(bbox_annotation)[:100]}")
                    if isinstance(bbox_annotation, str):
                        # Parse JSON string nếu cần
                        try:
                            bbox_annotation = json.loads(bbox_annotation)
                        except:
                            pass
                    
                    # Store annotation trong map để inject vào text sau
                    if img_id:
                        image_annotations_map[img_id] = bbox_annotation
                
                img_info = {
                    "index": len(result["images"]),
                    "id": img_id,
                    "page_index": page.get('index', 0),  # Page number (0-indexed)
                    "bbox": img.get("bbox"),
                    "base64": img.get("image_base64"),
                    "annotation": bbox_annotation,
                }
                result["images"].append(img_info)
    
    # Combine markdown
    full_text = "\n\n".join(markdown_parts)
    
    # Inject image server URLs for ALL images (not just ones with annotations)
    import urllib.parse
    for img_info in result["images"]:
        img_id = img_info.get("id")
        if not img_id:
            continue
            
        # Placeholder format: ![img-0.jpeg](img-0.jpeg)
        old_placeholder = f"![{img_id}]({img_id})"
        
        # Build new URL with image server
        new_url = img_id  # Default: keep original
        if image_server_base_url and project_path and pdf_filename:
            try:
                img_index = img_id.split("-")[1].split(".")[0]  # "img-0.jpeg" -> "0"
                images_folder = f"{pdf_filename}_images"
                image_filename = f"image_{img_index}.png"
                # URL encode the path
                encoded_path = urllib.parse.quote(f"{project_path}/{images_folder}/{image_filename}")
                new_url = f"{image_server_base_url}/images/{encoded_path}"
            except Exception as e:
                print(f"[DEBUG] Error building image URL for {img_id}: {e}")
        
        new_placeholder = f"![{img_id}]({new_url})"
        
        # Replace old placeholder with new placeholder
        # Note: We do NOT inject description here anymore
        # batch_process_all.py will handle the full format: [IMAGE: type] Description... [View: url]
        full_text = full_text.replace(old_placeholder, new_placeholder)
    
    # Inject table content: replace [tbl-X.md](tbl-X.md) with actual markdown table
    for tbl_id, tbl_content in tables_map.items():
        # Format: [tbl-0.md](tbl-0.md)
        old_placeholder = f"[{tbl_id}]({tbl_id})"
        # Replace with actual table content (with a header for clarity)
        new_content = f"\n**[Table: {tbl_id}]**\n\n{tbl_content}\n"
        full_text = full_text.replace(old_placeholder, new_content)
        print(f"[DEBUG] Injected table {tbl_id} content into text")
    
    result["text"] = full_text
    
    # Extract annotations nếu có
    if "document_annotation" in ocr_response:
        annotation_data = ocr_response["document_annotation"]
        # Nếu annotation là string JSON, parse nó thành dict
        if isinstance(annotation_data, str):
            try:
                result["annotations"] = json.loads(annotation_data)
            except:
                result["annotations"] = annotation_data
        else:
            result["annotations"] = annotation_data
    
    return result


def load_pdf(
    file_path: Path,
    *,
    use_mistral: bool = True,
    mistral_public_url: Optional[str] = None,  # Nếu có URL công khai của PDF
    include_images: bool = True,  # Mặc định bật để lấy ảnh
    table_format: str = "markdown",
    extract_header: bool = False,
    extract_footer: bool = False,
    bbox_annotation_format: Optional[Any] = None,
    document_annotation_format: Optional[Any] = None,
    image_server_base_url: Optional[str] = None,  # Base URL image server
    project_path: Optional[str] = None,  # Project path trong data/
) -> Optional[Dict[str, Any]]:
    """
    Đọc PDF, ưu tiên dùng Mistral AI OCR nếu có, fallback về pypdf.
    
    Args:
        file_path: Đường dẫn file PDF (local)
        use_mistral: Ưu tiên dùng Mistral AI (default: True)
        mistral_public_url: URL công khai của PDF (nếu có, sẽ dùng thay vì local file)
        include_images: Lấy ảnh base64 từ PDF (default: True)
        table_format: Format bảng ("markdown" hoặc "html", default: "markdown")
        extract_header: Tách header riêng (default: False)
        extract_footer: Tách footer riêng (default: False)
        bbox_annotation_format: Format cho bbox annotation (Pydantic model hoặc dict)
        document_annotation_format: Format cho document annotation (Pydantic model hoặc dict)
        
    Returns:
        Dict với keys: 'text', 'images', 'annotations' hoặc None nếu lỗi
        Nếu dùng pypdf fallback, chỉ có 'text', 'images' và 'annotations' sẽ là empty list/None
    """
    if not file_path.exists():
        return None
    
    # Thử Mistral AI OCR trước (nếu có API key và requests)
    mistral_api_key = os.getenv("MISTRAL_API_KEY")
    if use_mistral and mistral_api_key and requests:
        try:
            # Check if PDF needs to be split (>8 pages)
            pdf_chunks = _split_pdf_to_chunks(file_path)
            
            if not pdf_chunks:
                print(f"[PDF] Cannot split PDF, falling back to pypdf")
                raise ValueError("Cannot split PDF for chunked processing")
            
            # If using public URL, can't chunk - just try once
            if mistral_public_url:
                pdf_chunks = [None]  # Signal to use URL instead
            
            # Process each chunk
            all_results = []
            api_url = "https://api.mistral.ai/v1/ocr"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {mistral_api_key}",
            }
            
            for chunk_idx, chunk_bytes in enumerate(pdf_chunks):
                print(f"[PDF] Processing chunk {chunk_idx + 1}/{len(pdf_chunks)}...")
                
                # Build document payload
                if mistral_public_url:
                    document_payload = {
                        "type": "document_url",
                        "document_url": mistral_public_url,
                    }
                else:
                    # Base64 encode the chunk
                    chunk_base64 = base64.b64encode(chunk_bytes).decode("utf-8")
                    document_payload = {
                        "type": "document_url",
                        "document_url": f"data:application/pdf;base64,{chunk_base64}",
                    }
                
                ocr_payload = {
                    "model": "mistral-ocr-latest",
                    "document": document_payload,
                    "table_format": table_format,
                    "include_image_base64": include_images,
                }
                
                if extract_header:
                    ocr_payload["extract_header"] = True
                if extract_footer:
                    ocr_payload["extract_footer"] = True
                
                # Add annotation formats
                if bbox_annotation_format:
                    if isinstance(bbox_annotation_format, dict):
                        ocr_payload["bbox_annotation_format"] = {
                            "type": "json_schema",
                            "json_schema": {
                                "schema": bbox_annotation_format,
                                "name": "bbox_annotation",
                                "strict": True
                            }
                        }
                    else:
                        ocr_payload["bbox_annotation_format"] = bbox_annotation_format
                
                if document_annotation_format:
                    if isinstance(document_annotation_format, dict):
                        ocr_payload["document_annotation_format"] = {
                            "type": "json_schema",
                            "json_schema": {
                                "schema": document_annotation_format,
                                "name": "document_annotation",
                                "strict": True
                            }
                        }
                    else:
                        ocr_payload["document_annotation_format"] = document_annotation_format
                
                # Call Mistral OCR API
                response = requests.post(api_url, json=ocr_payload, headers=headers, timeout=180)
                
                if response.status_code != 200:
                    error_detail = response.text[:500]
                    print(f"[PDF] Chunk {chunk_idx + 1} error: {error_detail}")
                    continue  # Skip this chunk, try next
                
                ocr_response = response.json()
                
                # Adjust page indices for chunks after the first
                page_offset = chunk_idx * MISTRAL_MAX_PAGES
                if page_offset > 0 and "pages" in ocr_response:
                    for page in ocr_response["pages"]:
                        if "index" in page:
                            page["index"] += page_offset
                
                # Extract content
                content = _extract_mistral_content(
                    ocr_response,
                    image_server_base_url=image_server_base_url,
                    project_path=project_path,
                    pdf_filename=file_path.stem,
                )
                
                if content["text"]:
                    all_results.append(content)
                    print(f"[PDF]   ✓ Chunk {chunk_idx + 1}: {len(content['text'])} chars, {len(content.get('images', []))} images")
            
            # Merge all results
            if all_results:
                merged_text = "\n\n".join([r["text"] for r in all_results])
                merged_images = []
                for r in all_results:
                    merged_images.extend(r.get("images", []))
                
                # Use first annotation (document-level)
                merged_annotations = all_results[0].get("annotations")
                
                final_result = {
                    "text": merged_text,
                    "images": merged_images,
                    "annotations": merged_annotations,
                }
                
                print(f"[PDF] ✓ Total: {len(merged_text)} chars, {len(merged_images)} images from {len(pdf_chunks)} chunks")
                return final_result
            else:
                print(f"[PDF] No content extracted from any chunk, fallback to pypdf")
        
        except ValueError as e:
            pass
        except Exception as e:
            print(f"[PDF] Mistral OCR error for {file_path.name}: {e}, fallback to pypdf")
    
    # Fallback: dùng pypdf (chỉ có text, không có images/annotations)
    if PdfReader:
        try:
            reader = PdfReader(str(file_path))
            pages_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            result_text = "\n\n".join(pages_text) if pages_text else None
            if result_text:
                print(f"[PDF] ✓ Extracted text using pypdf from {file_path.name}")
                # Return dict format tương tự Mistral OCR
                return {
                    "text": result_text,
                    "images": [],  # pypdf không extract images
                    "annotations": None,  # pypdf không có annotations
                }
            return None
        except Exception as e:
            print(f"[PDF] Error reading {file_path.name} with pypdf: {e}")
            return None
    
    print(f"[PDF] No PDF reader available (pypdf not installed)")
    return None


if __name__ == "__main__":
    """Test script để chạy riêng pdf.py"""
    import sys
    import io
    from pathlib import Path
    from dotenv import load_dotenv
    
    # Fix encoding cho Windows console
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    
    # Load .env từ root project
    root_dir = Path(__file__).parent.parent  # src/pdf.py -> src -> RAG_Chat
    env_file = root_dir / ".env"
    if env_file.exists():
        load_dotenv(env_file)
    
    # Lấy file PDF từ command line hoặc dùng file mặc định
    if len(sys.argv) > 1:
        pdf_path = Path(sys.argv[1])
    else:
        # Tìm file PDF đầu tiên trong data/
        data_dir = root_dir / "data"
        pdf_files = list(data_dir.rglob("*.pdf"))
        if pdf_files:
            pdf_path = pdf_files[0]
            print(f"[TEST] Using first PDF found: {pdf_path}")
        else:
            print("[TEST] Error: No PDF file provided and no PDF found in data/")
            print("[TEST] Usage: python pdf.py <path_to_pdf>")
            sys.exit(1)
    
    if not pdf_path.exists():
        print(f"[TEST] Error: File not found: {pdf_path}")
        sys.exit(1)
    
    print(f"[TEST] Testing PDF: {pdf_path}")
    print(f"[TEST] File size: {pdf_path.stat().st_size / 1024:.2f} KB")
    print("-" * 60)
    
    # Test với Mistral AI (nếu có key)
    mistral_key = os.getenv("MISTRAL_API_KEY")
    if mistral_key:
        print("[TEST] Testing with Mistral AI OCR...")
        print("-" * 60)
        
        # Define annotation schemas theo document (line 318-411)
        # BBox annotation format - cho các ảnh/figure trong PDF
        bbox_schema = {
            "type": "object",
            "properties": {
                "image_type": {
                    "type": "string",
                    "description": "The type of the image (e.g., chart, diagram, photo)"
                },
                "short_description": {
                    "type": "string",
                    "description": "A brief description in English describing the image"
                },
                "summary": {
                    "type": "string",
                    "description": "A detailed summary of the image content"
                }
            },
            "required": ["image_type", "short_description", "summary"],
            "additionalProperties": False
        }
        
        # Document annotation format - cho toàn bộ document
        doc_schema = {
            "type": "object",
            "properties": {
                "document_type": {
                    "type": "string",
                    "description": "The type of document (e.g., invoice, receipt, contract)"
                },
                "main_topic": {
                    "type": "string",
                    "description": "The main topic or subject of the document"
                },
                "key_information": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of key information extracted from document"
                }
            },
            "required": ["document_type", "main_topic"],
            "additionalProperties": False
        }
        
        # Image server configuration
        image_server_url = os.getenv("IMAGE_SERVER_URL")
        # Get project path relative to data/ directory
        data_dir = root_dir / "data"
        try:
            project_relative = pdf_path.parent.relative_to(data_dir)
        except ValueError:
            # If PDF is not in data/, don't use project path
            project_relative = None
        
        result = load_pdf(
            pdf_path,
            use_mistral=True,
            include_images=True,  # Bật để lấy ảnh
            extract_header=False,
            extract_footer=False,
            bbox_annotation_format=bbox_schema,  # Enable bbox annotation
            document_annotation_format=doc_schema,  # Enable document annotation
            image_server_base_url=image_server_url,  # Inject image server URL
            project_path=str(project_relative) if project_relative else None,
        )
        
        if result and result.get("text"):
            text = result["text"]
            images = result.get("images", [])
            annotations = result.get("annotations")
            
            print(f"\n[TEST] ✓ Success! Extracted {len(text)} characters")
            print(f"[TEST] Found {len(images)} images with URLs injected")
            if annotations:
                print(f"[TEST] Found document annotations")
            print(f"\n[TEST] Preview (first 800 chars):\n")
            print(text[:800])
            if len(text) > 800:
                print("\n... (truncated)")
            
            print(f"\n[TEST] Result returned as dict with keys: {list(result.keys())}")
            print(f"[TEST] Ready for importDB to process and chunk!")
        else:
            print("[TEST] ✗ Failed to extract text with Mistral")
    else:
        print("[TEST] MISTRAL_API_KEY not found, testing with pypdf fallback...")
        print("-" * 60)
        result = load_pdf(pdf_path, use_mistral=False)
        
        if result and result.get("text"):
            text = result["text"]
            print(f"\n[TEST] ✓ Success! Extracted {len(text)} characters")
            print(f"[TEST] Preview (first 500 chars):\n")
            print(text[:500])
            if len(text) > 500:
                print("\n... (truncated)")
            
            # Lưu ra file txt
            output_file = pdf_path.with_suffix('.txt')
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(text)
                print(f"\n[TEST] ✓ Saved full text to: {output_file}")
            except Exception as e:
                print(f"\n[TEST] ✗ Error saving to file: {e}")
        else:
            print("[TEST] ✗ Failed to extract text")
    
    print("\n" + "=" * 60)
    print("[TEST] Done!")
