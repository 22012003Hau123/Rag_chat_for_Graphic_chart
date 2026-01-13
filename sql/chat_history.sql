-- Chat History Tables for Supabase (Graphic Chart Project)
-- Run this in Supabase SQL Editor
-- Tables prefixed with 'chart_' to avoid conflicts with other projects

-- Enable UUID extension if not already enabled
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Conversations table
CREATE TABLE IF NOT EXISTS chart_chat_conversations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title TEXT DEFAULT 'New Chat',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Messages table
CREATE TABLE IF NOT EXISTS chart_chat_messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    conversation_id UUID NOT NULL REFERENCES chart_chat_conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Index for fast message lookup by conversation
CREATE INDEX IF NOT EXISTS idx_chart_messages_conversation ON chart_chat_messages(conversation_id);

-- Index for ordering conversations
CREATE INDEX IF NOT EXISTS idx_chart_conversations_updated ON chart_chat_conversations(updated_at DESC);
