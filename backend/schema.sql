CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE decisions (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    raw_input TEXT NOT NULL,
    decision TEXT NOT NULL,
    reasoning TEXT,
    alternatives_rejected TEXT[],
    status VARCHAR(20) NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'revisited', 'superseded')),
    related_decision_ids INTEGER[],
    source VARCHAR(50),
    capture_scope VARCHAR(50),
    confirmation_id UUID UNIQUE,
    scope VARCHAR(50),
    valid_from DATE,
    valid_until DATE,
    embedding VECTOR(384),
    mirrored_to_notion BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);