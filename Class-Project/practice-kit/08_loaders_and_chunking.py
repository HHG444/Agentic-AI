# %% [markdown]
# # 08 - Document loaders & chunking (Nov 22, 2.4.3 / 2.5)
# Loader = reads content. Splitter = cuts it into chunks. They are separate steps.
# chunk_size counts CHARACTERS for character splitters (tokens for token splitters).

# %%
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA = Path("data")
print("Working dir:", Path.cwd(), "| data folder found:", DATA.exists())

# %% Load a text file (TextLoader if langchain-community is installed, plain Python otherwise)
try:
    from langchain_community.document_loaders import TextLoader

    documents = TextLoader(str(DATA / "support_notes.txt"), encoding="utf-8").load()
except ImportError:
    documents = [Document(page_content=(DATA / "support_notes.txt").read_text(encoding="utf-8"),
                          metadata={"source": str(DATA / "support_notes.txt")})]
print("Loaded documents:", len(documents), "| metadata:", documents[0].metadata)

# %% The overlap example from class: ABCDEFGHIJ, size 4, overlap 1
demo = RecursiveCharacterTextSplitter(chunk_size=4, chunk_overlap=1, separators=[""])
print(demo.split_text("ABCDEFGHIJ"))  # expected ['ABCD', 'DEFG', 'GHIJ']

# %% Real split: paragraphs first, then lines, spaces, characters
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50,
                                          separators=["\n\n", "\n", " ", ""])
chunks = splitter.split_documents(documents)
for i, c in enumerate(chunks, 1):
    print(f"\nChunk {i} ({len(c.page_content)} chars) {c.metadata}\n{c.page_content}")

# %% CSV: one Document per row
try:
    from langchain_community.document_loaders import CSVLoader

    rows = CSVLoader(str(DATA / "support_tickets.csv"), encoding="utf-8").load()
    print("\nCSV rows as documents:", len(rows))
    print(rows[0].page_content)
except ImportError:
    print("Install langchain-community for CSVLoader")

# %% PDF (needs: pip install pypdf). Scanned PDFs need OCR first.
# from langchain_community.document_loaders import PyPDFLoader
# pages = PyPDFLoader("data/your_policy.pdf").load()   # one Document per page
