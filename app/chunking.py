"""Text chunking utilities using LangChain's RecursiveCharacterTextSplitter.

This module provides text splitting functionality optimized for RAG applications,
preserving document boundaries and creating meaningful chunk sizes.
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def make_splitter(
    chunk_size_chars: int = 1800,
    chunk_overlap_chars: int = 200
) -> RecursiveCharacterTextSplitter:
    """Create a RecursiveCharacterTextSplitter with optimal settings.
    
    RecursiveCharacterTextSplitter attempts to split text at natural boundaries
    like paragraphs and sentences, making it ideal for preserving semantic meaning.
    
    Args:
        chunk_size_chars: Target chunk size in characters
        chunk_overlap_chars: Number of characters to overlap between chunks
        
    Returns:
        Configured RecursiveCharacterTextSplitter instance
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_chars,
        chunk_overlap=chunk_overlap_chars,
        length_function=len,
        is_separator_regex=False,
        # Default separators work well: ["\n\n", "\n", " ", ""]
        # This tries paragraph breaks, then line breaks, then spaces, then characters
    )


def split_passage(
    doc_id: str,
    text: str,
    splitter: RecursiveCharacterTextSplitter,
    metadata: dict = None
) -> List[Document]:
    """Split a passage into chunks and return as LangChain Documents.
    
    Args:
        doc_id: Unique identifier for the source document
        text: Text content to split
        splitter: Configured text splitter
        metadata: Additional metadata to include in each chunk
        
    Returns:
        List of Document objects with proper metadata
    """
    if not text or not text.strip():
        return []
    
    # Split the text into chunks
    chunks = splitter.split_text(text)
    
    documents = []
    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
            
        # Create metadata for this chunk
        chunk_metadata = {
            "doc_id": doc_id,
            "chunk_id": f"{doc_id}:chunk:{i}",
            "chunk_index": i,
            "total_chunks": len(chunks),
            "chunk_char_count": len(chunk),
        }
        
        # Add any additional metadata
        if metadata:
            chunk_metadata.update(metadata)
        
        # Create Document
        doc = Document(
            page_content=chunk,
            metadata=chunk_metadata
        )
        documents.append(doc)
    
    return documents


def split_documents_batch(
    records: List[dict],
    splitter: RecursiveCharacterTextSplitter,
    text_field: str = "text"
) -> List[Document]:
    """Split multiple records into chunks efficiently.
    
    Args:
        records: List of record dictionaries containing text to split
        splitter: Configured text splitter
        text_field: Name of the field containing text to split
        
    Returns:
        List of all Document chunks from all records
    """
    all_documents = []
    
    for record in records:
        doc_id = record.get("doc_id", record.get("id", "unknown"))
        text = record.get(text_field, "")
        
        if not text:
            continue
        
        # Prepare metadata (exclude the text field to avoid duplication)
        metadata = {k: v for k, v in record.items() if k != text_field}
        
        # Split this record
        documents = split_passage(doc_id, text, splitter, metadata)
        all_documents.extend(documents)
    
    return all_documents


def estimate_chunks(text: str, chunk_size: int = 1800, chunk_overlap: int = 200) -> int:
    """Estimate number of chunks that will be created from text.
    
    Args:
        text: Text to estimate
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
        
    Returns:
        Estimated number of chunks
    """
    if not text:
        return 0
    
    text_length = len(text)
    if text_length <= chunk_size:
        return 1
    
    # Rough estimation: each chunk after the first advances by (chunk_size - chunk_overlap)
    effective_chunk_advance = chunk_size - chunk_overlap
    remaining_text = text_length - chunk_size
    additional_chunks = (remaining_text + effective_chunk_advance - 1) // effective_chunk_advance
    
    return 1 + additional_chunks


def get_chunking_stats(documents: List[Document]) -> dict:
    """Calculate statistics for a set of chunked documents.
    
    Args:
        documents: List of Document objects
        
    Returns:
        Dictionary with chunking statistics
    """
    if not documents:
        return {"total_chunks": 0}
    
    chunk_lengths = [len(doc.page_content) for doc in documents]
    
    # Group by source document
    doc_chunks = {}
    for doc in documents:
        doc_id = doc.metadata.get("doc_id", "unknown")
        if doc_id not in doc_chunks:
            doc_chunks[doc_id] = 0
        doc_chunks[doc_id] += 1
    
    return {
        "total_chunks": len(documents),
        "total_source_documents": len(doc_chunks),
        "avg_chunks_per_document": sum(doc_chunks.values()) / len(doc_chunks),
        "min_chunks_per_document": min(doc_chunks.values()),
        "max_chunks_per_document": max(doc_chunks.values()),
        "avg_chunk_length": sum(chunk_lengths) / len(chunk_lengths),
        "min_chunk_length": min(chunk_lengths),
        "max_chunk_length": max(chunk_lengths),
        "total_characters": sum(chunk_lengths)
    }