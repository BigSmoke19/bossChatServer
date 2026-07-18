import os
import json
import hashlib
from difflib import SequenceMatcher
from typing import List, Optional, Dict, Any

import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# ---------------------------------------------------------------------------
# Chroma setup
# ---------------------------------------------------------------------------
# NOTE: swapped to a multilingual model since queries/menu mix English/Arabic
# and transliterated spellings (e.g. "fahita" for "fajita"). If your data is
# strictly English, all-MiniLM-L6-v2 is fine and faster; multilingual models
# are slightly heavier but far more robust to mixed-language/typo input.
huggingface_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

chroma_client = chromadb.PersistentClient(path="chroma_persistent_storage")
collection_name = "menu_qa_collection"
collection = chroma_client.get_or_create_collection(
    name=collection_name, embedding_function=huggingface_ef
)

MENU_STATE_FILE = "last_embedded_menu.json"

# Chroma's default distance metric here is L2/cosine depending on config;
# lower = closer match. Tune this against your real menu — print distances
# via /debug/query and pick a cutoff that separates true hits from noise.
DISTANCE_THRESHOLD = 1.0

# Similarity ratio cutoff for the keyword/fuzzy fallback matcher.
KEYWORD_MATCH_THRESHOLD = 0.55


# ---------------------------------------------------------------------------
# Menu-change detection
# ---------------------------------------------------------------------------
def _menu_hash(menu: List[Dict[str, Any]]) -> str:
    serialized = json.dumps(menu, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _load_last_menu_hash() -> Optional[str]:
    if not os.path.exists(MENU_STATE_FILE):
        return None
    try:
        with open(MENU_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get("hash")
    except (json.JSONDecodeError, OSError):
        return None


def _save_last_menu_hash(menu_hash: str) -> None:
    with open(MENU_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump({"hash": menu_hash}, f)


# ---------------------------------------------------------------------------
# Turning menu JSON into embeddable text
# ---------------------------------------------------------------------------
def menu_item_to_text(item: Dict[str, Any]) -> str:
    parts = [
        f"Name: {item.get('name', '')}",
        f"Category: {item.get('category', '')}",
        f"Description: {item.get('description', '')}",
    ]
    if item.get("descriptionA"):
        parts.append(f"Arabic Description: {item.get('descriptionA')}")
    if item.get("price") is not None:
        parts.append(f"Price: {item.get('price')}")
    if item.get("additions"):
        parts.append(f"Additions: {item.get('additions')}")
    if item.get("subItems"):
        parts.append(f"Sub items: {', '.join(item.get('subItems'))}")
    if item.get("ingredients"):
        parts.append(f"Ingredients: {', '.join(item.get('ingredients'))}")
    return "\n".join(parts)


def load_documents_from_menu(menu: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    print("==== Loading documents from menu json ====")
    documents = []
    for item in menu:
        documents.append({"id": item["id"], "text": menu_item_to_text(item)})
    return documents


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 20) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


def chunk_documents(documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
    print("==== Splitting docs into chunks ====")
    chunked_documents = []
    for doc in documents:
        chunks = split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            chunked_documents.append({"id": f"{doc['id']}_chunk{i+1}", "text": chunk})
    return chunked_documents


def index_menu(menu: List[Dict[str, Any]]) -> None:
    """(Re)build the Chroma collection from a menu json array."""
    print("==== (Re)indexing menu into Chroma ====")

    existing = collection.get()
    if existing and existing.get("ids"):
        collection.delete(ids=existing["ids"])

    documents = load_documents_from_menu(menu)
    chunked_documents = chunk_documents(documents)

    ids = [d["id"] for d in chunked_documents]
    texts = [d["text"] for d in chunked_documents]
    metadatas = [{"item_id": d["id"].split("_chunk")[0]} for d in chunked_documents]

    if not ids:
        return

    print("==== Generating embeddings & inserting chunks into db ====")
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)


def ensure_menu_indexed(menu: Optional[List[Dict[str, Any]]]) -> None:
    if not menu:
        return

    new_hash = _menu_hash(menu)
    old_hash = _load_last_menu_hash()

    if new_hash != old_hash:
        index_menu(menu)
        _save_last_menu_hash(new_hash)
    else:
        print("==== Menu unchanged, skipping re-embedding ====")


# ---------------------------------------------------------------------------
# Retrieval: vector search with a distance cutoff + fuzzy keyword fallback
# ---------------------------------------------------------------------------
def query_documents(question: str, n_results: int = 4):
    """Returns (relevant_chunks, retrieved_item_ids, debug_rows).

    Chunks whose distance exceeds DISTANCE_THRESHOLD are dropped instead of
    being returned just because they were the "closest of a bad bunch."
    This is what previously let an unrelated item (e.g. "crispy chicken")
    leak into context for a query like "fahita" that didn't actually match
    anything well.
    """
    results = collection.query(
        query_texts=[question],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0] if results.get("documents") else []
    metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
    distances = results.get("distances", [[]])[0] if results.get("distances") else []

    relevant_chunks = []
    retrieved_item_ids = set()
    debug_rows = []

    for doc, meta, dist in zip(docs, metadatas, distances):
        item_id = meta.get("item_id") if meta else None
        debug_rows.append({"item_id": item_id, "distance": dist, "chunk": doc})
        if dist <= DISTANCE_THRESHOLD:
            # Stitch the ID onto the chunk here (context-build time), not
            # into the embedded text itself — this gives the model an
            # explicit, unambiguous "ID: X / Name: Y" pairing to copy from,
            # without polluting the embedding space with a random id string.
            labeled_chunk = f"ID: {item_id}\n{doc}" if item_id else doc
            relevant_chunks.append(labeled_chunk)
            if item_id:
                retrieved_item_ids.add(item_id)

    print("==== Vector search distances ====", debug_rows)
    return relevant_chunks, sorted(retrieved_item_ids), debug_rows


_SPLIT_PATTERN = None


def split_query_into_items(question: str) -> List[str]:
    """Break a compound order like '1 cheese burger with 1 pepsi' into
    separate fragments ['1 cheese burger', '1 pepsi'] so each item gets its
    own retrieval instead of one item's text drowning out another's in a
    single combined embedding (e.g. 'burger' dominating so 'pepsi' never
    surfaces in the top-n results).
    """
    import re

    global _SPLIT_PATTERN
    if _SPLIT_PATTERN is None:
        _SPLIT_PATTERN = re.compile(
            r"\s*(?:,|&|\+|/| with | and | plus | مع | و )\s*",
            re.IGNORECASE,
        )

    fragments = [f.strip() for f in _SPLIT_PATTERN.split(question) if f.strip()]
    return fragments if fragments else [question]


def retrieve_context(question: str, per_fragment_results: int = 3):
    """Retrieve relevant chunks for a (possibly compound) question by
    splitting it into per-item fragments and querying each separately, then
    merging/deduping. This is what actually fixes the 'burger drowns out
    drink' failure mode — n_results=4 on the whole sentence only, dominated
    by the majority item, so a minority item never clears the threshold.
    """
    fragments = split_query_into_items(question)

    merged_chunks: List[str] = []
    merged_ids = set()
    all_debug_rows = []
    seen_chunk_keys = set()

    for fragment in fragments:
        chunks, ids, debug_rows = query_documents(fragment, n_results=per_fragment_results)
        all_debug_rows.append({"fragment": fragment, "rows": debug_rows})
        for chunk in chunks:
            key = chunk[:60]  # cheap de-dup key
            if key not in seen_chunk_keys:
                seen_chunk_keys.add(key)
                merged_chunks.append(chunk)
        merged_ids.update(ids)

    return merged_chunks, sorted(merged_ids), all_debug_rows, fragments


def keyword_fallback_match(question: str, menu: Optional[List[Dict[str, Any]]]) -> List[str]:
    """Cheap fuzzy match against item name/category to catch typos,
    transliterations, or short queries the embedding model misses
    (e.g. "fahita" vs "Fajita")."""
    if not menu:
        return []

    q = question.lower().strip()
    if not q:
        return []

    scored = []
    for item in menu:
        name = str(item.get("name", "")).lower()
        category = str(item.get("category", "")).lower()
        substring_hit = 1.0 if (name and (name in q or q in name)) else 0.0
        score = max(
            SequenceMatcher(None, q, name).ratio(),
            SequenceMatcher(None, q, category).ratio(),
            substring_hit,
        )
        if score >= KEYWORD_MATCH_THRESHOLD:
            scored.append((score, item["id"]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item_id for _, item_id in scored[:3]]


def keyword_fallback_match_multi(fragments: List[str], menu: Optional[List[Dict[str, Any]]]) -> List[str]:
    """Run the fuzzy fallback per fragment (not on the whole compound sentence)
    so a minority item like a drink isn't diluted by a burger that dominates
    the raw string similarity ratio."""
    if not menu:
        return []
    ids = set()
    for fragment in fragments:
        ids.update(keyword_fallback_match(fragment, menu))
    return sorted(ids)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add an item to the user's cart",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {
                        "type": "string",
                        "description": "Must be copied exactly from the 'ID:' line paired with this item's 'Name:' in the retrieved context.",
                    },
                    "item_name": {
                        "type": "string",
                        "description": "The exact 'Name:' value from the context this item_id was copied from. Used to cross-check the id is correct.",
                    },
                    "quantity": {"type": "integer"},
                    "notes": {
                        "type": "string",
                        "description": "Special instructions, e.g. 'no onions'",
                    },
                },
                "required": ["item_id", "item_name", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cart",
            "description": "Get the current contents of the user's cart",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]] = []
    cart: List[Dict[str, Any]] = []
    menu: Optional[List[Dict[str, Any]]] = None


class DebugQueryRequest(BaseModel):
    question: str
    menu: Optional[List[Dict[str, Any]]] = None


def build_system_prompt(question: str, cart: List[Dict[str, Any]], menu: Optional[List[Dict[str, Any]]]) -> str:
    # Split compound orders ("1 cheese burger with 1 pepsi") into fragments
    # and retrieve per-fragment, so a minority item (a drink) doesn't get
    # crowded out of the top-n results by a dominant item (burgers) when
    # the whole sentence is embedded as one query.
    relevant_chunks, retrieved_item_ids, _, fragments = retrieve_context(question)

    # Hybrid fallback: for any fragment where vector search didn't clear the
    # distance threshold, try a fuzzy keyword match against item names.
    if menu:
        missing_ids = set(keyword_fallback_match_multi(fragments, menu)) - set(retrieved_item_ids)
        if missing_ids:
            id_to_item = {item["id"]: item for item in menu}
            for i in missing_ids:
                if i in id_to_item:
                    relevant_chunks.append(f"ID: {i}\n{menu_item_to_text(id_to_item[i])}")
            retrieved_item_ids = sorted(set(retrieved_item_ids) | missing_ids)
            print("==== Used keyword fallback ====", missing_ids)

    if not relevant_chunks:
        retrieved_item_ids = []

    context = "\n\n".join(relevant_chunks) if relevant_chunks else "No matching menu items found."

    if menu:
        valid_ids = [item["id"] for item in menu]
    else:
        valid_ids = retrieved_item_ids

    return f"""
You are Boss, the ordering assistant for Boss Burger.

RELEVANT MENU CONTEXT (retrieved for this question)
Each item below has an explicit "ID:" line directly above its "Name:" line.
When you call add_to_cart, you MUST copy the item_id from the "ID:" line that
sits directly above the matching "Name:" — never guess, recall, or invent an
id from memory, and never use an id that isn't paired with the item's name
right here in this context.
{context}

VALID ITEM IDS (sanity-check only — cross-reference against the ID/Name pairs above; do NOT pick an id from here on its own)
{json.dumps(valid_ids)}

CURRENT CART
{json.dumps(cart, ensure_ascii=False)}

Rules:
- Only recommend menu items that exist in the context above.
- item_id MUST be copied exactly from the "ID:" line paired with the correct "Name:" in the context above.
- If the context says "No matching menu items found", say you couldn't find that item instead of guessing or substituting a different one.
- If the customer asks about ingredients, use the description in the context.
- If the customer asks about categories, use the category field.
- If the customer asks about available additions, use additions.
- If an item has subItems, mention them when appropriate.
- If the message is in Arabic the reply must be in Arabic.
- Never invent menu items.
- Keep replies short and friendly.

CRITICAL — Tool use is mandatory, not optional:
- Whenever the customer asks to order, add, or get something ("I'll take a...", "add a...", "give me a...", "can I get..."), you MUST call the add_to_cart function. Do not just say it in text.
- If the customer's message names MULTIPLE distinct items (e.g. "a cheeseburger with a pepsi"), you MUST call add_to_cart ONCE PER DISTINCT ITEM, each with its own item_id and quantity. Never fold a second item into the "notes" field of a different item's add_to_cart call — notes are only for modifications to that SAME item (e.g. "no onions"), never a way to mention a separate menu item.
- NEVER say or imply that an item was added, ordered, or is in the cart unless you actually called add_to_cart for THAT SPECIFIC item in this turn. Text-only confirmations without a matching tool call are strictly forbidden — this includes mentioning an item in your reply text or in another item's notes without a real add_to_cart call for it.
- If a named item does not appear in the context above and you cannot confidently match it to a VALID ITEM ID, do NOT call add_to_cart for it and do NOT mention it as added — tell the customer you couldn't find that item, while still adding the items you could confidently match.
- If you are unsure whether the user wants to order, ask a clarifying question instead of guessing — do not call add_to_cart AND do not claim it was added.
- If the customer asks what's in their cart, you MUST call get_cart rather than guessing from memory.

Examples:
- User: "I'll take two boss burgers" -> call add_to_cart with item_id of the boss burger, quantity 2. Then reply briefly, e.g. "Added 2 Boss Burgers to your cart!"
- User: "1 cheese burger with 1 pepsi" -> call add_to_cart TWICE: once for the cheeseburger (quantity 1), once for the pepsi (quantity 1). Do NOT write "with pepsi" into the cheeseburger's notes.
- User: "what's in my cart?" -> call get_cart first, then answer using the returned result.
- User: "what's in the boss burger?" -> no tool call, just answer from the context above.
"""


def call_groq(conversation: List[Dict[str, Any]]) -> Dict[str, Any]:
    response = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": conversation,
            "tools": TOOLS,
            "tool_choice": "auto",
        },
        timeout=30,
    )
    data = response.json()

    if not response.ok:
        raise RuntimeError(data.get("error", {}).get("message", "Groq request failed"))

    if not data.get("choices"):
        raise RuntimeError("No choices returned from Groq")

    return data


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        if not req.menu and not req.messages:
            return {"reply": "Menu is required.", "cartActions": []}

        # 1. Re-embed the menu only if it changed (or hasn't been embedded yet).
        ensure_menu_indexed(req.menu)

        # 2. Find the latest user question to drive retrieval.
        user_messages = [m for m in req.messages if m.get("role") == "user"]
        question = user_messages[-1]["content"] if user_messages else ""

        # 3. Build the system prompt from RAG context (+ keyword fallback).
        system_prompt = build_system_prompt(question, req.cart, req.menu)

        conversation: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *req.messages,
        ]

        cart_actions: List[Dict[str, Any]] = []

        for _ in range(3):
            data = call_groq(conversation)
            message = data["choices"][0]["message"]

            tool_calls = message.get("tool_calls")
            if tool_calls:
                conversation.append(message)

                for call in tool_calls:
                    args = json.loads(call["function"]["arguments"])
                    name = call["function"]["name"]

                    if name == "add_to_cart":
                        item_id = args.get("item_id")
                        claimed_name = str(args.get("item_name", "")).strip().lower()
                        menu_item = next(
                            (i for i in (req.menu or []) if i.get("id") == item_id), None
                        )

                        if menu_item is None:
                            result = {
                                "success": False,
                                "error": f"item_id {item_id!r} does not exist in the menu. "
                                         f"Re-check the 'ID:' line paired with '{args.get('item_name')}' in the context and try again.",
                            }
                        elif claimed_name and SequenceMatcher(
                            None, claimed_name, str(menu_item.get("name", "")).lower()
                        ).ratio() < 0.6:
                            result = {
                                "success": False,
                                "error": f"item_id {item_id!r} actually belongs to "
                                         f"'{menu_item.get('name')}', not '{args.get('item_name')}'. "
                                         f"Find the correct ID paired with '{args.get('item_name')}' and retry.",
                            }
                        else:
                            cart_actions.append({"type": "add", **args})
                            result = {"success": True, "added": args}
                    elif name == "get_cart":
                        result = {"cart": req.cart}
                    else:
                        result = {"error": f"unknown tool {name}"}

                    conversation.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(result),
                        }
                    )

                continue

            return {"reply": message.get("content"), "cartActions": cart_actions}

        return {"reply": "Sorry, something went wrong.", "cartActions": cart_actions}

    except Exception as exc:  # noqa: BLE001
        print(exc)
        return {"reply": "Sorry, I'm having trouble right now."}


@app.post("/debug/query")
def debug_query(req: DebugQueryRequest):
    """Inspect raw retrieval for a question without going through the LLM.
    Use this to tune DISTANCE_THRESHOLD / KEYWORD_MATCH_THRESHOLD against
    your real menu data."""
    ensure_menu_indexed(req.menu)
    relevant_chunks, retrieved_item_ids, debug_rows, fragments = retrieve_context(req.question)
    fallback_ids = keyword_fallback_match_multi(fragments, req.menu) if req.menu else []

    return {
        "question": req.question,
        "fragments": fragments,
        "distance_threshold": DISTANCE_THRESHOLD,
        "vector_results_per_fragment": debug_rows,
        "vector_passed_threshold_item_ids": retrieved_item_ids,
        "keyword_fallback_item_ids": fallback_ids,
        "missing_from_vector": sorted(set(fallback_ids) - set(retrieved_item_ids)),
    }


@app.get("/chat/status")
def status():
    return {"status": "operational", "service": "chat-api", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)