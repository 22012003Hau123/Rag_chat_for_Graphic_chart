"""
FastAPI Web Application for RAG Chatbot

This provides a web interface and REST API for the RAG system:
- REST API endpoint for asking questions
- Simple HTML/JavaScript chat interface
- CORS support for frontend development
- Health check endpoint

Usage:
    python app.py
    Then visit: http://localhost:8000
"""

import os
import tempfile
import subprocess
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# FastAPI imports
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form  # type: ignore
from fastapi.responses import HTMLResponse  # type: ignore
from fastapi.staticfiles import StaticFiles  # type: ignore
from fastapi.templating import Jinja2Templates  # type: ignore
from fastapi.middleware.cors import CORSMiddleware  # type: ignore
from pydantic import BaseModel

# Our RAG system
from src.rag_chain import RAGChain
from src.configuration import resolve_config_path
from src.session_manager import SessionManager
from src.chat_history import get_chat_history
from src.clip_image_search import get_clip_image_search

# Global variables to hold RAG chain and session manager
rag_chain: Optional[RAGChain] = None
session_manager: Optional[SessionManager] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI.
    Initializes RAG chain on startup and cleans up on shutdown.
    """
    global rag_chain, session_manager
    
    # Startup: Initialize RAG chain
    print("\n" + "="*60)
    print("INITIALIZING RAG SYSTEM")
    print("="*60)
    
    try:
        config_path = resolve_config_path()
        print(f"Using configuration: {config_path}")
        rag_chain = RAGChain(config_path=config_path)
        
        # Initialize CLIP Image Search and Sync Cache
        print("\nInitializing CLIP Image Search...")
        clip_searcher = get_clip_image_search()
        if clip_searcher:
            # Sync cache on startup
            print("🔄 Syncing image cache from Supabase...")
            clip_searcher.sync_from_supabase()
            clip_searcher.build_cache_from_local()
        
        # Initialize SessionManager
        print("\nInitializing Session Manager...")
        session_manager = SessionManager(
            cleanup_interval_minutes=10
        )
        
        # Cleanup old chat history (older than 30 days)
        # Start background scheduler to run daily
        import threading
        import time as time_module
        
        def background_tasks():
            while True:
                # 1. Daily Chat Cleanup (>30 days)
                try:
                    chat_history = get_chat_history()
                    if chat_history:
                        cleaned = chat_history.cleanup_old_conversations(days=30)
                        if cleaned > 0:
                            print(f"🧹 Auto-cleaned {cleaned} old conversations (>30 days)")
                except Exception as e:
                    print(f"⚠️ Cleanup error: {e}")
                
                # 2. Hourly CLIP Cache Sync
                try:
                    # Sync every check (we sleep for 1 hour approx, can refine logic if needed)
                    # For simplicity, we sync image cache every time this loop runs
                    # Actually, let's run this loop every hour, and cleanup logic can check time or just run hourly (harmless if no old chats)
                    clip = get_clip_image_search()
                    if clip:
                        # Lightweight check
                        clip.sync_from_supabase()
                        clip.build_cache_from_local()
                except Exception as e:
                     print(f"⚠️ CLIP Sync error: {e}")

                # Sleep 1 hour (3600s). Chat cleanup running hourly is fine (idempotent)
                time_module.sleep(3600)
        
        cleanup_thread = threading.Thread(target=background_tasks, daemon=True)
        cleanup_thread.start()
        print("⏰ Background scheduler started (Chat Cleanup + Image Sync)")
        
        print("\nRAG system ready!")
    except Exception as e:
        print(f"\nError initializing RAG system: {e}")
        print("Make sure:")
        print("1. Vector index exists (run src/ingest.py first)")
        print("2. OPENAI_API_KEY is set in environment")
        raise
    
    print("="*60 + "\n")
    
    yield
    
    # Shutdown: Cleanup if needed
    print("\nShutting down RAG system...")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="RAG Chatbot API",
    description="Retrieval-Augmented Generation chatbot for document Q&A",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Setup templates
templates = Jinja2Templates(directory="templates")


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class QuestionRequest(BaseModel):
    """Request model for asking questions."""
    question: str
    method: str = "similarity"
    session_id: Optional[str] = None  # Frontend-generated UUID


class AnswerResponse(BaseModel):
    """Response model for answers."""
    answer: str
    sources: list[str]
    method_used: str
    session_id: str  # Return session_id to frontend


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint - returns API information and available endpoints."""
    return {
        "name": "RAG Chatbot API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "ask": "/ask"
        }
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring.
    Returns 200 if system is healthy, 503 if not initialized.
    """
    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized"
        )
    
    return {
        "status": "healthy",
        "rag_chain": "initialized",
        "vector_store": "loaded",
        "embedding_model": "ready",
        "llm": "configured"
    }


# ============================================================================
# Conversation History API Endpoints
# ============================================================================

@app.get("/api/conversations")
async def list_conversations():
    """Get list of all conversations."""
    chat_history = get_chat_history()
    if not chat_history:
        raise HTTPException(status_code=503, detail="Chat history service not available")
    
    conversations = chat_history.list_conversations()
    return {"conversations": conversations}


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get a specific conversation with all messages."""
    chat_history = get_chat_history()
    if not chat_history:
        raise HTTPException(status_code=503, detail="Chat history service not available")
    
    data = chat_history.get_conversation(conversation_id)
    if not data:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    return data


@app.post("/api/conversations")
async def create_conversation(title: str = "New Chat"):
    """Create a new conversation."""
    chat_history = get_chat_history()
    if not chat_history:
        raise HTTPException(status_code=503, detail="Chat history service not available")
    
    conv_id = chat_history.create_conversation(title)
    if not conv_id:
        raise HTTPException(status_code=500, detail="Failed to create conversation")
    
    return {"id": conv_id, "title": title}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a conversation and all its messages."""
    chat_history = get_chat_history()
    if not chat_history:
        raise HTTPException(status_code=503, detail="Chat history service not available")
    
    success = chat_history.delete_conversation(conversation_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete conversation")
    
    return {"status": "deleted", "id": conversation_id}


@app.put("/api/conversations/{conversation_id}/title")
async def update_conversation_title(conversation_id: str, request: Request):
    """Update conversation title."""
    chat_history = get_chat_history()
    if not chat_history:
        raise HTTPException(status_code=503, detail="Chat history service not available")
    
    body = await request.json()
    new_title = body.get("title", "")
    
    if not new_title:
        raise HTTPException(status_code=400, detail="Title is required")
    
    success = chat_history.update_title(conversation_id, new_title)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to update title")
    
    return {"status": "updated", "id": conversation_id, "title": new_title}


# Helper function for file type detection
def _detect_file_type(filename: str) -> str:
    """
    Determine file type from filename extension.
    
    Returns: 'image', 'pdf', or 'unknown'
    """
    import os
    ext = os.path.splitext(filename)[1].lower()
    
    if ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp']:
        return 'image'
    elif ext == '.pdf':
        return 'pdf'
    else:
        return 'unknown'


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(
    question: str = Form(...),
    image: Optional[UploadFile] = File(None),
    method: str = Form("mmr"),
    session_id: Optional[str] = Form(None)
):
    """
    Main question-answering endpoint using RAG with optional image analysis.
    
    Now supports:
    - Text-only questions (original functionality)
    - Image + text questions (vision analysis + RAG)
    - Session-based conversation memory
    
    Returns answer with source references and session_id.
    """
    if rag_chain is None or session_manager is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized. Please check logs."
        )
    
    # Generate session ID if not provided
    import uuid
    session_id_str = session_id or str(uuid.uuid4())
    
    print(f"\n📝 Received request: '{question}'")
    print(f"🆔 Session ID: {session_id_str[:8]}...")
    
    # Handle file if provided (image or document)
    file_context = ""
    temp_file_path = None
    
    if image:  # 'image' parameter name kept for backward compatibility
        file_type = _detect_file_type(image.filename)
        print(f"📎 File attached: {image.filename} (type: {file_type})")
        
        # PURE IMAGE SEARCH: Detect if user wants to FIND/LOCATE an image (not analyze it)
        # Keywords that indicate SEARCH intent (user wants to know WHERE this image is from)
        search_intent_keywords = [
            # Vietnamese - tìm kiếm
            'tìm', 'tim', 'kiếm', 'kiem',  # find, search
            'ở đâu', 'o dau', 'chỗ nào', 'cho nao',  # where
            'nằm ở', 'nam o',  # located at
            'thuộc', 'thuoc',  # belongs to
            'từ đâu', 'tu dau',  # from where
            'file nào', 'file nao',  # which file
            'tài liệu nào', 'tai lieu nao',  # which document
            
            # French - recherche
            'où', 'ou',  # where
            'trouve', 'trouver',  # find
            'cherche', 'chercher',  # search
            'quel fichier', 'quel document',  # which file/document
            'dans quel',  # in which
            'provient', 'vient de',  # comes from
            'localiser',  # locate
            
            # English - search
            'find', 'search', 'locate',
            'where', 'which file', 'which document',
            'from which', 'belongs to',
            'source', 'origin'
        ]
        
        # Keywords that indicate ANALYSIS intent (user wants to understand the image content)
        analysis_intent_keywords = [
            # Vietnamese
            'phân tích', 'phan tich',  # analyze
            'mô tả', 'mo ta',  # describe
            'giải thích', 'giai thich',  # explain
            'là gì', 'la gi',  # what is
            'nghĩa là', 'nghia la',  # means
            'nội dung', 'noi dung',  # content
            'cho biết', 'cho biet',  # tell me about
            
            # French
            'analyser', 'analyse',
            'décrire', 'décrire', 'description',
            'expliquer', 'explication',
            "c'est quoi", 'qu\'est-ce',
            'contenu',
            
            # English
            'analyze', 'analyse', 'analysis',
            'describe', 'description',
            'explain', 'explanation',
            'what is', 'what does', 'what are',
            'how does', 'how to',
            'tell me about', 'content'
        ]
        
        question_lower = question.lower()
        
        # Check for search intent
        has_search_intent = any(kw in question_lower for kw in search_intent_keywords)
        has_analysis_intent = any(kw in question_lower for kw in analysis_intent_keywords)
        
        # Pure image search = has search keywords AND no analysis keywords
        is_pure_image_search = (
            file_type == 'image' and
            has_search_intent and
            not has_analysis_intent
        )
        
        if is_pure_image_search:
            print("🔍 IMAGE SEARCH: Feature matching")
            
            try:
                from src.vision_analyzer import save_uploaded_image, cleanup_temp_image
                import os
                
                temp_file_path = save_uploaded_image(image)
                
                # CLIP Image Search (semantic similarity)
                try:
                    from src.clip_image_search import get_clip_image_search
                    clip_searcher = get_clip_image_search()
                    
                    if clip_searcher:
                        # Build CLIP cache if not exists
                        if len(clip_searcher.embeddings) == 0:
                            print("📥 Building CLIP cache from local images...")
                            clip_searcher.build_cache_from_local()
                        
                        matches = clip_searcher.search(temp_file_path, top_k=1)
                        
                        cleanup_temp_image(temp_file_path)
                        
                        if matches:
                            best_match = matches[0]
                            doc_name = best_match['doc_name']
                            source_url = best_match.get('source_url', '')
                            source_filename = best_match.get('source_filename', '')
                            similarity = best_match.get('score', 0)
                            
                            # Build source for list - use source_url if available
                            if source_url and source_filename:
                                source_for_list = f"[{source_filename}]({source_url})"
                            else:
                                # No source document found
                                source_for_list = doc_name
                            
                            return AnswerResponse(
                                answer=f"""✅ Image trouvée! (Similarité: {similarity:.1%})
**Document:** {source_filename or doc_name} **Image:** [Voir l'image]({best_match['image_url']})""",
                                sources=[source_for_list],
                                method_used="clip_semantic_search",
                                session_id=session_id_str
                            )
                        else:
                            return AnswerResponse(
                                answer="❌ Aucune image correspondante trouvée.",
                                sources=[],
                                method_used="clip_semantic_search",
                                session_id=session_id_str
                            )
                    else:
                        print("⚠️ CLIP searcher not available")
                        cleanup_temp_image(temp_file_path)
                except Exception as e:
                    print(f"⚠️ CLIP search error: {e}")
                    import traceback
                    traceback.print_exc()
                    cleanup_temp_image(temp_file_path)
            except Exception as e:
                print(f"⚠️ Mistral search error: {e}")
                import traceback
                traceback.print_exc()
                if temp_file_path:
                    cleanup_temp_image(temp_file_path)
            
            # Note: Fallback to vision analysis if CLIP search fails
            # (removed broken direct_image_search code)
            
            # For pure image search, return "not found" instead of doing vision analysis
            return AnswerResponse(
                answer="❌ Aucune image correspondante trouvée. L'image que vous avez fournie ne correspond à aucune image dans notre base de données.",
                sources=[],
                method_used="clip_semantic_search",
                session_id=session_id_str
            )
        
        # NORMAL FLOW: Vision analysis for content questions
        try:
            if file_type == 'image':
                # Image analysis with vision model
                from src.vision_analyzer import VisionAnalyzer, save_uploaded_image, cleanup_temp_image
                
                temp_file_path = save_uploaded_image(image)
                
                vision_config = rag_chain.config.get('llm', {})
                vision_model = vision_config.get('vision_model', 'gpt-4o-mini')
                
                analyzer = VisionAnalyzer(model=vision_model)
                image_analysis = analyzer.analyze_image(temp_file_path, question)
                
                file_context = f"\n\n[Image Context]\n{image_analysis}\n"
                print(f"✓ Vision analysis complete")
                
            elif file_type == 'pdf':
                # PDF → Convert to images → Vision analysis
                from src.vision_analyzer import VisionAnalyzer, save_uploaded_image, cleanup_temp_image
                from pdf2image import convert_from_path
                import os
                
                # Save PDF temporarily
                temp_file_path = save_uploaded_image(image)
                
                print(f"📄 Converting PDF to images for vision analysis...")
                
                # Convert PDF pages to images
                try:
                    # Convert only first 5 pages to avoid excessive cost
                    images = convert_from_path(
                        temp_file_path, 
                        dpi=150,  # Good quality for vision
                        first_page=1,
                        last_page=5  # Limit to first 5 pages
                    )
                    
                    print(f"✓ Converted {len(images)} pages to images")
                    
                    # Initialize vision analyzer
                    vision_config = rag_chain.config.get('llm', {})
                    vision_model = vision_config.get('vision_model', 'gpt-4o-mini')
                    analyzer = VisionAnalyzer(model=vision_model)
                    
                    # Analyze each page
                    page_analyses = []
                    for i, img in enumerate(images, 1):
                        # Save image temporarily
                        temp_img_path = f"/tmp/pdf_page_{i}_{os.urandom(8).hex()}.png"
                        img.save(temp_img_path, 'PNG')
                        
                        # Vision analysis
                        analysis = analyzer.analyze_image(temp_img_path, question)
                        page_analyses.append(f"--- Page {i} ---\n{analysis}")
                        
                        # Clean up temp image
                        try:
                            os.remove(temp_img_path)
                        except:
                            pass
                    
                    # Combine all page analyses
                    combined_analysis = "\n\n".join(page_analyses)
                    file_context = f"\n\n[PDF Analysis - {len(images)} pages]\n{combined_analysis}\n"
                    print(f"✓ PDF vision analysis complete")
                    
                except Exception as e:
                    print(f"⚠️  PDF conversion error: {e}")
                    file_context = f"\n\n[Note: Could not analyze PDF: {str(e)}]"
                
            else:
                file_context = f"\n\n[Note: Unsupported file type: {file_type}]"
                print(f"⚠️  Unsupported file type: {file_type}")
            
        except Exception as e:
            print(f"❌ Error processing file: {e}")
            import traceback
            traceback.print_exc()
            # Continue without file analysis rather than failing completely
            file_context = f"\n\n[Note: File was provided but could not be processed: {str(e)}]"
    
    # Get or create session
    session = session_manager.get_or_create_session(session_id_str)
    
    try:
        # Format question with file context
        # Important: Keep original question clear so conversation context works
        if file_context:
            # Add file context as additional information, not replacing question
            enhanced_question = f"""{question}

[INFORMATION ADDITIONNELLE DU FICHIER JOINT]
{file_context.strip()}
[FIN DU FICHIER]

Note: Utilisez l'historique de conversation pour comprendre le contexte de cette question."""
        else:
            enhanced_question = question
        
        result = rag_chain.query(
            question=enhanced_question,
            method=method,
            session=session
        )
        
        # Save messages to database for chat history
        try:
            chat_history = get_chat_history()
            if chat_history:
                conv_id = session_id_str
                existing = chat_history.get_conversation(conv_id)
                if not existing:
                    title = chat_history.generate_title_from_message(question)
                    chat_history.supabase.table("chart_chat_conversations").insert({
                        "id": conv_id,
                        "title": title
                    }).execute()
                chat_history.add_message(conv_id, "user", question)
                chat_history.add_message(conv_id, "assistant", result["answer"])
        except Exception as save_err:
            print(f"⚠️ Chat history save error: {save_err}")
        
        return AnswerResponse(
            answer=result["answer"],
            sources=result["sources"],
            method_used=method,
            session_id=session_id_str
        )
        
    except Exception as e:
        print(f"Error processing question: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}"
        )
    
    finally:
        # Clean up temporary file
        if temp_file_path:
            from src.vision_analyzer import cleanup_temp_image
            cleanup_temp_image(temp_file_path)


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a document.
    
    Accepts PDF files, processes them using ingest_single_file.py,
    and adds chunks to the vector database.
    """
    if not rag_chain:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    # Validate file type
    allowed_extensions = ['.pdf']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file_ext}. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Create temp file
    temp_file = None
    try:
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp:
            content = await file.read()
            temp.write(content)
            temp_file = temp.name
        
        print(f"\n{'='*60}")
        print(f"PROCESSING UPLOAD: {file.filename}")
        print(f"Temp file: {temp_file}")
        print(f"{'='*60}\n")
        
        # Run ingestion script
        # Pass the original filename via --storage-path to ensure correct metadata and source name
        cmd = ['python', 'ingest_single_file.py', '--file', temp_file, '--storage-path', file.filename]
        
        result = subprocess.run(
            cmd,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        if result.returncode != 0:
            error_msg = result.stderr or "Processing failed"
            print(f"❌ Ingestion failed: {error_msg}")
            raise HTTPException(status_code=500, detail=f"Document processing failed: {error_msg}")
        
        # Parse output to get chunk count
        output = result.stdout
        chunks_created = 0
        for line in output.split('\n'):
            # Match output from batch_process_all.py: "✓ Inserted 5 documents to Supabase"
            if 'Inserted' in line and 'documents' in line:
                try:
                    # Extract number between 'Inserted' and 'documents'
                    # Line format: "✓ Total inserted: 3 documents"
                    parts = line.split('Inserted')[1].split('documents')[0]
                    # Remove non-digit characters (like ':')
                    num_str = ''.join(filter(str.isdigit, parts))
                    if num_str:
                        chunks_created = int(num_str)
                except:
                    pass
        
        print(f"✅ Document processed successfully: {chunks_created} chunks created\n")
        
        return {
            "success": True,
            "filename": file.filename,
            "chunks_created": chunks_created,
            "message": "Document uploaded and processed successfully"
        }
        
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="Processing timeout - file too large")
    except Exception as e:
        print(f"❌ Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp file
        if temp_file and os.path.exists(temp_file):
            try:
                os.unlink(temp_file)
            except Exception as e:
                print(f"Warning: Could not delete temp file {temp_file}: {e}")



@app.get("/chat", response_class=HTMLResponse)
async def chat_interface(request: Request):
    """Serve the HTML chat interface."""
    return templates.TemplateResponse("chat.html", {"request": request})


# We'll add server startup in the next step


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8001,
        reload=True
    )
