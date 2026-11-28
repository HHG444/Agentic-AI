# %% [markdown]
# # 09 - Embeddings & similarity (0.1.3.0-Testing_embeddings_n_models.ipynb, corrected)
# Same model -> same vector length, whatever the input length. MiniLM = 384 dims.
# THE CLASS BUG: embed_documents(text) with a plain string embeds every CHARACTER (158 chars -> 158 vectors).
# Use embed_query(text) for one vector, or embed_documents([text]) for a list.

# %%
from common.embeddings import cosine, get_embeddings

emb = get_embeddings()  # sentence-transformers/all-MiniLM-L6-v2 (downloads once, then cached)
print("Model:", emb.model_label)

text = ("langchain is a framework for developing llm appls powered by llms. "
        "It connects different components such as models, prompts, configuration settings")

# %% One text -> one vector. Length = model dimension, NOT text length.
vector = emb.embed_query(text)
print("characters:", len(text), "| vector dims:", len(vector), "| first 5:", [round(x, 4) for x in vector[:5]])
for sample in ["L", "langchain", text]:
    print(f"{sample[:25]!r:30} -> {len(emb.embed_query(sample))} dims")

# %% Correct vs incorrect embed_documents usage
print("embed_documents([text]) ->", len(emb.embed_documents([text])), "vector(s)")
print("embed_documents(list(text)) ->", len(emb.embed_documents(list(text))),
      "vectors  <- what passing a plain string effectively does")

# %% Cosine similarity (higher = closer in direction) and Euclidean distance (lower = closer)
words = ["king", "queen", "man", "water bottle"]
vecs = emb.embed_documents(words)
print("\ncosine similarity matrix:")
print(" " * 14 + "".join(f"{w[:10]:>12}" for w in words))
for w, v in zip(words, vecs):
    print(f"{w[:12]:>14}" + "".join(f"{cosine(v, u):12.3f}" for u in vecs))
# Note: `a in b` is membership, never semantic similarity.

# %% Semantic search over support chunks
chunks = [
    "Customers can check the status of an existing support ticket.",
    "Warranty eligibility depends on the product and purchase date.",
    "Printer troubleshooting includes checking power and connectivity.",
]
query = "My printer will not connect."
qv = emb.embed_query(query)
for score, c in sorted(((cosine(qv, cv), c) for c, cv in zip(chunks, emb.embed_documents(chunks))), reverse=True):
    print(f"{score:.3f} | {c}")

# %% [markdown]
# ## Other demos from class (uncomment when packages/credentials are available)
# Hosted OpenAI / Azure embeddings (1536 dims for text-embedding-3-small):
# ```python
# from common.llm_client import client
# r = client.embeddings.create(model="text-embedding-3-small", input=["first phrase", "second phrase"])
# print(len(r.data[0].embedding))        # Azure: model = your EMBEDDING DEPLOYMENT name
# ```
# GloVe static word vectors (50 dims) - pip install gensim:
# ```python
# import gensim.downloader as api
# wv = api.load("glove-wiki-gigaword-50"); print(wv.most_similar("king", topn=5))
# ```
# BERT token-level vectors (768 per token):
# ```python
# from transformers import AutoTokenizer, AutoModel; import torch
# tok = AutoTokenizer.from_pretrained("bert-base-uncased"); m = AutoModel.from_pretrained("bert-base-uncased").eval()
# inputs = tok("Machine learning is amazing", return_tensors="pt")
# with torch.no_grad(): out = m(**inputs)
# print(tok.convert_ids_to_tokens(inputs["input_ids"][0]), out.last_hidden_state.shape)  # (1, tokens, 768)
# ```
# Image (ViT) and text+image (CLIP) - uses data/boarding details.png:
# ```python
# from PIL import Image; from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
# img = Image.open("data/boarding details.png").convert("RGB")
# p = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224"); vit = AutoModel.from_pretrained("google/vit-base-patch16-224")
# print(vit(**p(images=img, return_tensors="pt")).last_hidden_state[:, 0, :].shape)  # CLS vector, 768
# clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32"); cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
# o = clip(**cp(text=["boarding details", "a cat"], images=img, return_tensors="pt", padding=True))
# print(o.logits_per_image.softmax(dim=1))   # which caption matches the image best
# ```
