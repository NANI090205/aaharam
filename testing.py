# recipe_bot_app.py
# Local Recipe Assistant (RAG with Streamlit)
# Author: K. Venkata Jagapathi Babu

import streamlit as st
import json
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# ----------------------------
# Config
# ----------------------------
DATA_PATH = "data/finalrecipes.json"   # your JSON dataset
EMBED_MODEL = "all-MiniLM-L6-v2"       # embeddings for semantic search
GEN_MODEL_PATH = "recipe_gpt2_convo"   # your trained GPT-2 model folder
TOP_K = 3
MAX_NEW_TOKENS = 150                   # new tokens to generate

# ----------------------------
# Load data
# ----------------------------
@st.cache_resource
def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

recipes = load_data()

# ----------------------------
# Build FAISS index
# ----------------------------
@st.cache_resource
def build_index(recipes):
    embed_model = SentenceTransformer(EMBED_MODEL)
    texts = [
        r["name"] + " " + ", ".join(r["ingredients"]) + " " + " ".join(r["instructions"])
        for r in recipes
    ]
    embeddings = embed_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return embed_model, index

embed_model, index = build_index(recipes)

# ----------------------------
# Load your trained GPT-2 generator
# ----------------------------
@st.cache_resource
def load_generator():
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL_PATH)
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        pad_token_id=tokenizer.eos_token_id
    )

generator = load_generator()

# ----------------------------
# Helpers
# ----------------------------
def compose_context(recipes, indices):
    seen = set()
    parts = []
    for i in indices:
        r = recipes[i]
        name = r.get("name","").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        ing = ", ".join(r.get("ingredients", []))
        instrs = r.get("instructions", [])
        instr_summary = " ".join(instrs[:2]) if instrs else ""
        nut = r.get("nutrition", {})
        nut_str = ", ".join(f"{k}: {v}" for k,v in (nut.items() if isinstance(nut, dict) else []))
        part = f"{name} — Ingredients: {ing}. {instr_summary}".strip()
        if nut_str:
            part += f" (Nutrition: {nut_str})"
        parts.append(part)
    return "\n\n".join(parts)

def retrieve_topk(query, embed_model, index, k=TOP_K):
    q_emb = embed_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    D, I = index.search(q_emb, k*3)
    I = I[0].tolist()
    unique_idxs = []
    seen_names = set()
    for idx in I:
        if idx < 0:
            continue
        name = recipes[idx].get("name","").strip()
        if name and name not in seen_names:
            unique_idxs.append(idx)
            seen_names.add(name)
        if len(unique_idxs) >= k:
            break
    return unique_idxs, None

def build_prompt(user_query, context_text):
    return (
        "You are a concise, helpful recipe assistant. "
        "Using ONLY the context recipes below, answer the user's question. "
        "Provide a short recipe: list the ingredients and numbered steps. "
        "Do not repeat the context. If the requested recipe is present, summarize it.\n\n"
        f"Context:\n{context_text}\n\n"
        f"User: {user_query}\n\n"
        f"Recipe Bot:"
    )

def clean_generated(text):
    text = text.replace("\n", " ").replace("..", ". ").strip()
    sent = text.split(". ")
    short = ". ".join(sent[:6]).strip()
    if not short.endswith("."):
        short += "."
    return short

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("Local Recipe Assistant (RAG)")
st.write("Ask a recipe question. This app searches your local recipe dataset and generates a grounded answer.")

query = st.text_input("Ask about a recipe (e.g., 'quick vegan breakfast with oats')", "")
k_val = st.slider("Number of recipes to consider for context (top-k)", 1, 5, 3)

if query:
    st.subheader("Bot answer")

    # Retrieve top-k relevant recipes
    idxs, _ = retrieve_topk(query, embed_model, index, k=k_val)
    ctx = compose_context(recipes, idxs)
    prompt = build_prompt(query, ctx)

    # Generate answer using your GPT-2 model
    out = generator(
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3
    )
    answer = clean_generated(out[0]["generated_text"].strip())
    st.write(answer)

    # Show context for transparency
    st.subheader("Context (top matches)")
    for rank, i in enumerate(idxs, start=1):
        r = recipes[i]
        st.markdown(f"**{rank}. {r.get('name')}** — Ingredients: {', '.join(r.get('ingredients',[]))}")
        with st.expander("Show full recipe"):
            st.write("Instructions:")
            for s_idx, s in enumerate(r.get("instructions", []), start=1):
                st.write(f"{s_idx}. {s}")
            nut = r.get("nutrition", {})
            if isinstance(nut, dict):
                st.write("Nutrition:")
                st.json(nut)
            else:
                st.write("Nutrition:", nut)
