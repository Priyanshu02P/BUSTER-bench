
import sys, json, time
cfg = json.load(open(sys.argv[1]))
from gliner import GLiNER
model = GLiNER.from_pretrained(cfg["model"])
if cfg["device"] != "cpu":
    import torch
    model = model.to(cfg["device"])
res, t0 = {}, time.time()
for n, w in enumerate(cfg["windows"]):
    res.setdefault(w["doc_id"], [])
    for e in model.predict_entities(w["text"], cfg["labels"], threshold=cfg["thr_min"]):
        res[w["doc_id"]].append([w["char_start"] + e["start"], w["char_start"] + e["end"], float(e["score"])])
    if n % 200 == 0: print(f"{n}/{len(cfg['windows'])} windows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
json.dump(res, open(cfg["out"], "w"))
