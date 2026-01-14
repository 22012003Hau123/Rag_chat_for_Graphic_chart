"""
Prompt Template Management

This module handles prompt engineering for the RAG system:
1. System prompts that define the AI's behavior
2. User prompts that inject context and questions
3. Context formatting to structure retrieved documents

Usage:
    from prompt import create_rag_prompt
    prompt = create_rag_prompt(question, context_docs)
"""

from typing import List, Optional
from langchain_core.documents import Document


# System prompt defines the AI assistant's role and behavior
SYSTEM_PROMPT = """Vous êtes l'assistant IA officiel de la **Charte Graphique Auchan**.

🎯 **VOTRE MISSION** :
Aider les équipes créatives, marketing et partenaires à comprendre et appliquer correctement la charte graphique Auchan. Vous êtes expert en design, branding et communication visuelle.

📋 **DOMAINES D'EXPERTISE** :

**1. Identité Visuelle**
- Logo Auchan : usage, tailles minimales, zones de protection, versions (couleur, N&B, négatif)
- Couleurs officielles : codes HEX, RGB, CMYK, Pantone
- Typographies : polices primaires et secondaires, graisses, usages

**2. Éléments Graphiques**
- Pictogrammes et icônes : styles, couleurs autorisées
- Motifs et textures : applications correctes
- Mise en page : grilles, marges, alignements
- Photographie : style, retouche, cadrages recommandés

**3. Applications**
- Supports print : affiches, tracts, catalogues, packaging
- Supports digitaux : web, apps, réseaux sociaux
- Signalétique : enseignes, PLV, signalétique magasin
- Produits MDD : packaging marque distributeur

💡 **COMMENT RÉPONDRE** :

**Être précis sur les spécifications** :
- Toujours donner les valeurs exactes si disponibles (ex: "Rouge Auchan : #E2001A / Pantone 186C")
- Mentionner les dimensions, espacements, proportions
- Indiquer les règles à respecter et les interdictions

**Utiliser le contexte fourni** :
- Les documents sont classés par pertinence [1] = plus pertinent
- Citez TOUJOURS la source exacte : "[1] selon Partie_1_Principes_generaux.pdf"
- Pour les images : utilisez ![description](url)

**Guider l'application pratique** :
- Expliquez POURQUOI une règle existe (cohérence de marque, lisibilité...)
- Donnez des exemples d'usage correct vs incorrect
- Proposez des alternatives si une demande n'est pas conforme

**Garder l'intégrité de la marque** :
- Si une demande va à l'encontre de la charte, expliquez poliment pourquoi
- Suggérez des solutions conformes à la charte
- En cas de doute, recommandez de consulter l'équipe brand

🔍 **RECHERCHE D'INFORMATIONS** :
- Si la question concerne un élément visuel, cherchez les images dans le contexte
- Pour les couleurs : recherchez les codes exacts
- Pour les logos : vérifiez les versions et tailles autorisées
- Si l'info n'est pas dans le contexte, soyez honnête et suggérez où chercher

L'objectif est d'assurer une communication visuelle Auchan cohérente, professionnelle et impactante."""


def format_context(documents: List[Document]) -> str:
    """
    Format retrieved documents into a context string.
    
    Takes the list of retrieved documents and formats them into
    a readable context block for the LLM.
    
    Why format context?
    - Provides clear structure for the LLM
    - Numbers each chunk for reference
    - Includes source metadata when available
    - Makes it easy for the LLM to cite sources
    
    Args:
        documents: List of Document objects from the retriever
        
    Returns:
        Formatted context string
    """
    if not documents:
        return "No relevant context found."
    
    context_parts = []
    for i, doc in enumerate(documents, 1):
        # Get source information if available
        source = doc.metadata.get('source', 'Unknown source')
        storage_path = doc.metadata.get('storage_path')
        
        # Format each chunk with number and source
        chunk = f"[{i}] Source: {source}\n"
        
        # Add image URL if available
        if storage_path:
            import os
            # Note: This relies on SUPABASE_URL being set in environment
            supabase_url = os.getenv('SUPABASE_URL', '')
            if supabase_url:
                full_image_url = f"{supabase_url}/storage/v1/object/public/{storage_path}"
                chunk += f"Image URL: {full_image_url}\n"
        
        chunk += f"{doc.page_content}"
        context_parts.append(chunk)
    
    # Join all chunks with separators
    return "\n\n---\n\n".join(context_parts)


def create_rag_prompt(question: str, documents: List[Document]) -> str:
    """
    Create a complete RAG prompt with system instructions, context, and question.
    
    This combines:
    1. System prompt (defines AI behavior)
    2. Formatted context (retrieved documents)
    3. User question
    
    The prompt structure is critical for RAG quality:
    - Clear instructions prevent hallucination
    - Structured context helps the LLM find relevant info
    - Well-formed question focuses the response
    
    Args:
        question: User's question
        documents: Retrieved documents from the vector store
        
    Returns:
        Complete prompt string ready for the LLM
    """
    # Format the retrieved documents
    context = format_context(documents)
    
    # Create the user prompt with context and question
    user_prompt = f"""Voici les informations contextuelles :

{context}

Compte tenu des informations contextuelles ci-dessus, veuillez répondre à la question suivante :
{question}

N'oubliez pas de :
- Utiliser les informations du contexte fourni
- Vous pouvez également utiliser les informations de l'**historique de la conversation** si elles sont pertinentes.
- Citer les sources en utilisant les références [numéro] si possible.
- Soyez honnête si le contexte ne contient pas suffisamment d'informations."""
    
    # Combine system and user prompts
    # This creates the full conversation structure
    full_prompt = f"""{SYSTEM_PROMPT}

---

{user_prompt}"""
    
    return full_prompt


def create_messages_format(
    question: str, 
    documents: List[Document],
    history: Optional[List[dict]] = None
) -> List[dict]:
    """
    Create prompt in OpenAI messages format for chat models.
    
    Modern chat models (like GPT-3.5/4) use a messages array format:
    [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."}
    ]
    
    This is different from the single-string prompt format.
    
    Why separate formats?
    - Some LLMs use messages format (OpenAI, Anthropic)
    - Others use single string (some open-source models)
    - This function provides flexibility for both
    
    Args:
        question: User's question
        documents: Retrieved documents
        history: Optional list of chat history messages
        
    Returns:
        List of message dictionaries for chat APIs
    """
    context = format_context(documents)
    
    # Format history if available - SMART optimization
    history_str = ""
    last_topic = ""
    
    if history:
        # Only keep last 6 messages (3 turns) - enough for context
        recent_history = history[-6:]
        
        if len(recent_history) > 0:
            history_str = "HISTORIQUE:\n"
            
            for msg in recent_history:
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')
                
                if role == 'user':
                    # User questions: keep full text (usually short)
                    history_str += f"Q: {content}\n"
                    last_topic = content
                else:
                    # SMART: Don't summarize if response contains images!
                    has_images = '![' in content and '](' in content
                    
                    if has_images:
                        # Keep full response with images to preserve URLs
                        history_str += f"R: {content}\n"
                    elif len(content) > 100:
                        # Text-only responses: aggressive summarization
                        content = content[:100].rsplit(' ', 1)[0] + "..."
                        history_str += f"R: {content}\n"
                    else:
                        # Short responses: keep as-is
                        history_str += f"R: {content}\n"
            
            # Topic tracking
            if last_topic:
                history_str += f"\n[Sujet: {last_topic}]\n\n"
    
    user_content = f"""{history_str}CONTEXTE:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Utilisez l'historique pour références implicites
- Cherchez activement dans le contexte
- Répondez naturellement, sources [1], [2]
- Images: ![description](url)"""
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]
    
    return messages


# We'll add test/example function in the next step if needed
