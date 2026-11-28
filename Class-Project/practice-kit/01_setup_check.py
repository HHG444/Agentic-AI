# %% [markdown]
# # 01 - Environment & connection check (LMS step 7-8)
# Confirms: right Python/kernel, packages installed, model reachable. Never prints your key.

# %%
import sys
from importlib.metadata import PackageNotFoundError, version

print("Python executable:", sys.executable)  # should point INSIDE your venv (myenv / my_environment)
print("Python version   :", sys.version.split()[0])

for pkg in [
    "openai", "python-dotenv", "langchain-core", "langchain-openai", "langchain-community",
    "langchain-text-splitters", "langchain-huggingface", "sentence-transformers",
    "transformers", "torch", "scikit-learn", "faiss-cpu", "gensim",
]:
    try:
        print(f"  {pkg:26s} {version(pkg)}")
    except PackageNotFoundError:
        print(f"  {pkg:26s} NOT INSTALLED")

# %%
from common.llm_client import describe, get_completion

print("Using", describe())
print(get_completion("hi"))
