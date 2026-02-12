import chromadb

CHROMA_DIR = "chromadb"
COLLECTION = "nasa_missions"

c = chromadb.PersistentClient(path=CHROMA_DIR)
col = c.get_collection(COLLECTION)

count = col.count()
print("collection count:", count)

batch = 500
offset = 0
to_delete = []

while True:
    r = col.get(limit=batch, offset=offset, include=["metadatas", "documents"])
    ids = r.get("ids", [])
    if not ids:
        break

    metas = r.get("metadatas") or []
    docs = r.get("documents") or []

    for i, _id in enumerate(ids):
        m = metas[i] or {}
        src = (m.get("source") or "")
        doc = (docs[i] or "")
        meta_text = (m.get("text") or "")  # in case older runs stored chunk text here
        hay = (src + "\n" + doc + "\n" + meta_text).lower()

        if ("apollo_13_sample" in hay) or ("small sample file" in hay) or ("sample excerpt" in hay):
            to_delete.append(_id)

    offset += batch

print("sample-like chunks found:", len(to_delete))

if to_delete:
    col.delete(ids=to_delete)
    print("deleted:", len(to_delete))
    print("count now:", col.count())
else:
    print("nothing to delete")
