"""Rebuild the document index from ./docs (PDF, TXT, MD)."""
import rag

if __name__ == "__main__":
    info = rag.ingest()
    print(f"Indexed {info['chunks']} chunks from {info['files']} files.")
    if info["empty_pages"]:
        print(f"WARNING: {info['empty_pages']} pages had no text (scanned PDF?). Those are not searchable.")
