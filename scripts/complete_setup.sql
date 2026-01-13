-- Complete setup for RAG with OpenAI text-embedding-3-small (1536 dims)
-- Run this in Supabase SQL Editor
-- Using HNSW index for better performance

-- 1. Enable pgvector extension (if not already enabled)
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Drop existing table and function
DROP FUNCTION IF EXISTS match_charts(vector(1536), float, int);
DROP TABLE IF EXISTS Graphic_chart_documents CASCADE;

-- 3. Create table
CREATE TABLE Graphic_chart_documents (
  id BIGSERIAL PRIMARY KEY,
  content TEXT NOT NULL,
  embedding VECTOR(1536) NOT NULL,
  metadata JSONB DEFAULT '{}',
  created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Create HNSW index for fast approximate nearest neighbor search
-- HNSW offers better query performance than IVFFlat
-- m = max connections per layer (default 16), ef_construction = size of dynamic candidate list (default 64)
CREATE INDEX Graphic_chart_documents_embedding_idx ON Graphic_chart_documents 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 5. Create RPC function for vector search
CREATE OR REPLACE FUNCTION match_charts(
  query_embedding vector(1536),
  match_threshold float DEFAULT 0.0,
  match_count int DEFAULT 5
)
RETURNS TABLE (
  id bigint,
  content text,
  metadata jsonb,
  similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT
    Graphic_chart_documents.id,
    Graphic_chart_documents.content,
    Graphic_chart_documents.metadata,
    1 - (Graphic_chart_documents.embedding <=> query_embedding) AS similarity
  FROM Graphic_chart_documents
  WHERE 1 - (Graphic_chart_documents.embedding <=> query_embedding) > match_threshold
  ORDER BY Graphic_chart_documents.embedding <=> query_embedding
  LIMIT match_count;
END;
$$;

-- 6. Grant permissions for authenticated and anon users (if using Supabase Auth)
-- ALTER TABLE Graphic_chart_documents ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY "Allow read access" ON Graphic_chart_documents FOR SELECT USING (true);

-- 7. Verify setup
SELECT 'Setup complete! Table: Graphic_chart_documents, Function: match_charts, Index: HNSW' as status;
