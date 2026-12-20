"""Let document_chunks hold either local (384) or OpenAI (1536) embeddings.

Revision ID: 9b1d2e4f7a10
Revises: 5c3731f1a312
"""
from alembic import op

revision = "9b1d2e4f7a10"
down_revision = "5c3731f1a312"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector")


def downgrade() -> None:
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1536)")
