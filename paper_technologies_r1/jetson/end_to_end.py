#!/usr/bin/env python3
"""J3: end-to-end benchmark of the prototype, client side (standard library + numpy + Pillow). Sequential requests.
Stages per image: read+decode, resize+tensor, request encoding, request (HTTP), post-processing; and total.
Raw binary request (Triton extension of KServe v2): header Inference-Header-Content-Length: 0, body = little-endian
tensor bytes of the single input; the reply is JSON (its length in the same header) followed by the output bytes.
https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/protocol/extension_binary_data.html
Server times are not in the reply: with --metrics-url they are differences of Triton's cumulative counters.
https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html
The optional web-app path uses only the route and field names you give; its login header is read from APP_HEADER."""
import argparse, collections, csv, http.client, io, json, os, re, sys, time, urllib.parse, uuid

import numpy as np
from PIL import Image

N_TEST = 325
STAGES = ["read_decode", "preprocess", "encode", "request", "postprocess", "total"]
SERVER = ["request", "queue", "compute_input", "compute_infer", "compute_output"]


def die(msg):
    sys.exit(f"ERROR: {msg}")


def preprocess(img):
    """torchvision Resize((224, 224)) + ToTensor() on a PIL image: Pillow bilinear (antialiased), /255, CHW."""
    a = np.asarray(img.resize((224, 224), getattr(Image, "Resampling", Image).BILINEAR), dtype=np.float32) / 255.0
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def load_set(data, csv_path):
    classes = sorted(d for d in os.listdir(data) if os.path.isdir(os.path.join(data, d)))
    files = [f"{c}/{f}" for c in classes for f in sorted(os.listdir(os.path.join(data, c)))
             if f.lower().endswith((".jpg", ".jpeg"))]
    if len(files) != N_TEST:
        die(f"found {len(files)} JPG images in the class folders of {data}, expected {N_TEST}")
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        head, rows = reader.fieldnames or [], {r["file"]: r for r in reader}
    if not {"file", "true", "pred"} <= set(head):
        die(f"{csv_path} needs the columns file, true, pred; it has {head}")
    if set(rows) != set(files):
        die(f"CSV and images differ, e.g. only on disk {sorted(set(files) - set(rows))[:2]}, "
            f"only in CSV {sorted(set(rows) - set(files))[:2]}")
    prob = [h[2:] for h in head if h.startswith("p_")]  # test_predictions.csv also names the classes in order
    if len(classes) != 4 or (prob and prob != classes) or any(classes[int(rows[f]["true"])] != f.split("/")[0] for f in files):
        die(f"class order differs: folders sort as {classes}; this does not match the CSV")
    return classes, [(f, int(rows[f]["true"]), int(rows[f]["pred"])) for f in files]


class Http:
    """One persistent connection; any status other than 200 ends the run."""

    def __init__(self, url):
        u = urllib.parse.urlsplit(url if "//" in url else "http://" + url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        self.conn, self.base = cls(u.hostname, u.port, timeout=60), u.path.rstrip("/")

    def __call__(self, method, path, body=None, headers=None):
        self.conn.request(method, self.base + path, body=body, headers=headers or {})
        r = self.conn.getresponse()
        data = r.read()
        if r.status != 200:
            die(f"{method} {self.base + path}: HTTP {r.status} {data[:200]!r}")
        return r.headers, data


def encode(x, name, fmt):
    if fmt == "binary":
        return x.astype("<f4").tobytes(), {"Content-Type": "application/octet-stream", "Inference-Header-Content-Length": "0"}
    body = {"inputs": [{"name": name, "shape": list(x.shape), "datatype": "FP32", "data": x.ravel().tolist()}]}
    return json.dumps(body).encode(), {"Content-Type": "application/json"}


def decode(headers, data):
    n = int(headers.get("Inference-Header-Content-Length") or 0)
    out = json.loads(data[:n] if n else data)["outputs"][0]
    size = (out.get("parameters") or {}).get("binary_data_size", out.get("binary_data_size"))
    if size is None:
        return np.asarray(out["data"], dtype=np.float32).ravel()
    kind = {"FP32": "<f4", "FP16": "<f2"}[out["datatype"]]
    return np.frombuffer(data[n:n + int(size)], kind).astype(np.float32)


def counters(metrics, path, model):
    total = collections.Counter()
    for line in metrics("GET", path)[1].decode().splitlines():
        m = re.match(r"(nv_inference_\w+)\{(.*)\}\s+(\S+)", line)
        if m and f'model="{model}"' in m.group(2):
            total[m.group(1)] += float(m.group(3))
    return total


def run_triton(a, classes, items):
    server = Http(a.url)
    meta = json.loads(server("GET", f"/v2/models/{a.model}")[1])
    inp, out = meta["inputs"], meta["outputs"]
    if not (len(inp) == 1 and len(out) == 1 and inp[0]["datatype"] == "FP32" and int(out[0]["shape"][-1]) == len(classes)
            and [int(s) for s in inp[0]["shape"]][1:] == [3, 224, 224]):
        die(f"unexpected model signature: {meta}")
    metrics, mpath = None, "/metrics"
    if a.metrics_url:
        u = urllib.parse.urlsplit(a.metrics_url)
        metrics, mpath = Http(f"{u.scheme}://{u.netloc}"), u.path if u.path not in ("", "/") else mpath

    def one(rel):
        t = [time.perf_counter()]
        with open(os.path.join(a.data, rel), "rb") as f:
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
        t.append(time.perf_counter()); x = preprocess(img)
        t.append(time.perf_counter()); body, head = encode(x, inp[0]["name"], a.format)
        t.append(time.perf_counter()); reply = server("POST", f"/v2/models/{a.model}/infer", body, head)
        t.append(time.perf_counter()); z = decode(*reply)
        if z.size != len(classes):
            die(f"{z.size} outputs for {len(classes)} classes")
        p = np.exp(z - z.max()); p /= p.sum(); k = int(p.argmax())
        t.append(time.perf_counter())
        ms = {s: 1000 * (t[i + 1] - t[i]) for i, s in enumerate(STAGES[:-1])}
        ms["total"] = 1000 * (t[-1] - t[0])
        return k, float(p[k]), ms

    for i in range(a.warmup):
        one(items[i % len(items)][0])
    before = counters(metrics, mpath, a.model) if metrics else None
    if metrics and "nv_inference_request_success" not in before:
        die(f"no nv_inference_* counters for model {a.model} at {a.metrics_url}")
    for rep in range(a.reps):
        for rel, true, ref in items:
            k, conf, ms = one(rel)
            row = dict(path=f"triton-{a.format}", rep=rep, file=rel, true=true, pytorch_pred=ref, pred=k,
                       confidence=round(conf, 6), **{f"{s}_ms": round(v, 4) for s, v in ms.items()})
            if metrics:
                after = counters(metrics, mpath, a.model)
                if after["nv_inference_request_success"] - before["nv_inference_request_success"] == 1:  # ours alone
                    for s in SERVER:
                        key = f"nv_inference_{s}_duration_us"
                        row[f"server_{s}_ms"] = (after[key] - before[key]) / 1000
                before = after
            yield row, meta
    server.conn.close()


def multipart(fields, file_field, filename, blob):
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
                 "Content-Type: image/jpeg\r\n\r\n".encode() + blob + f"\r\n--{b}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={b}"}


def run_app(a, classes, items):
    app = Http(a.app_url)
    fields = [f.split("=", 1) for f in a.app_form]
    extra = dict([os.environ["APP_HEADER"].split(": ", 1)]) if os.environ.get("APP_HEADER") else {}

    def one(rel):
        t0 = time.perf_counter()
        with open(os.path.join(a.data, rel), "rb") as f:
            blob = f.read()
        t1 = time.perf_counter()
        body, head = multipart(fields, a.app_file_field, os.path.basename(rel), blob)
        t2 = time.perf_counter()
        data = app("POST", a.app_route, body, {**head, **extra})[1]
        t3 = time.perf_counter()
        k, label = None, ""
        if a.app_label_field:
            reply = json.loads(data)
            if a.app_label_field not in reply:
                die(f"the app reply has no field {a.app_label_field!r}; its fields: {list(reply)}")
            label = str(reply[a.app_label_field])
            k = classes.index(label) if label in classes else int(label) if label.isdigit() else None
        t4 = time.perf_counter()
        ms = dict(read_decode=t1 - t0, encode=t2 - t1, request=t3 - t2, postprocess=t4 - t3, total=t4 - t0)
        return k, dict(app_label=label, **{f"{s}_ms": round(1000 * v, 4) for s, v in ms.items()})

    for i in range(a.warmup):
        one(items[i % len(items)][0])
    for rep in range(a.reps):
        for rel, true, ref in items:
            k, ms = one(rel)
            yield dict(path="app", rep=rep, file=rel, true=true, pytorch_pred=ref, pred=k, **ms)
    app.conn.close()


def summarise(rows):
    res = dict(requests=len(rows), stages_ms={})
    for name in [f"{s}_ms" for s in STAGES] + [f"server_{s}_ms" for s in SERVER]:
        v = [r[name] for r in rows if name in r]
        if v:
            res["stages_ms"][name[:-3]] = dict(n=len(v), mean=round(float(np.mean(v)), 3), median=round(float(np.median(v)), 3),
                                               p95=round(float(np.percentile(v, 95)), 3), p99=round(float(np.percentile(v, 99)), 3))
    got = [r for r in rows if r["pred"] is not None]
    if got:
        res.update(accuracy=sum(r["pred"] == r["true"] for r in got) / len(got),
                   agreement_with_pytorch=sum(r["pred"] == r["pytorch_pred"] for r in got) / len(got),
                   disagreeing_files=sorted({r["file"] for r in got if r["pred"] != r["pytorch_pred"]}))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="test folder with one subfolder per class, original JPG files")
    ap.add_argument("--csv", required=True, help="test_predictions.csv of the locked EfficientViT-B0 seed 42")
    ap.add_argument("--url", required=True, help="Triton HTTP base URL, e.g. http://HOST:PORT")
    ap.add_argument("--model", required=True, help="model name in Triton")
    ap.add_argument("--network", required=True, choices=["same-host", "lan"], help="path between client and server")
    ap.add_argument("--out", required=True, help="new folder for requests.csv and summary.json")
    ap.add_argument("--format", default="binary", choices=["binary", "json"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--metrics-url", help="Triton metrics URL, e.g. http://HOST:8002/metrics")
    ap.add_argument("--app-url", help="also time the web application (needs --app-route and --app-file-field)")
    ap.add_argument("--app-route", help="path of its upload/predict route")
    ap.add_argument("--app-file-field", help="multipart field name of the image")
    ap.add_argument("--app-form", action="append", default=[], help="extra form field NAME=VALUE (repeatable)")
    ap.add_argument("--app-label-field", help="JSON field of its reply that holds the predicted class")
    a = ap.parse_args(argv)
    if a.app_url and not (a.app_route and a.app_file_field):
        die("--app-url needs --app-route and --app-file-field. They are not guessed: take them from the application's "
            "code or its API description (FastAPI serves /openapi.json unless disabled)")
    classes, items = load_set(a.data, a.csv)
    os.makedirs(a.out)  # fails if it exists: earlier results are never overwritten
    rows, meta = [], {}
    for row, meta in run_triton(a, classes, items):
        rows.append(row)
    summary = dict(network=a.network, format=a.format, reps=a.reps, warmup=a.warmup, images=len(items), model=a.model,
                   platform=meta.get("platform"), versions=meta.get("versions"), triton=summarise(rows))
    save(a.out, rows, summary)  # before the web-app path, so that a failure there loses nothing
    if a.app_url:
        print("note: each web-app request is recorded in the application's audit trail")
        app_rows = list(run_app(a, classes, items))
        summary["app"] = summarise(app_rows)
        unmatched = sorted({r["app_label"] for r in app_rows if a.app_label_field and r["pred"] is None})
        if unmatched:  # an accuracy over the matching rows only would pass for the app's accuracy: report none
            for key in ("accuracy", "agreement_with_pytorch", "disagreeing_files"):
                summary["app"].pop(key, None)
            summary["app"]["labels_not_matching_a_class_folder"] = unmatched
            print(f"WARNING: app labels {unmatched} are not class folder names: no app accuracy", file=sys.stderr)
        save(a.out, rows + app_rows, summary)
    print(json.dumps(summary, indent=1))


def save(out, rows, summary):
    fields = ["path", "rep", "file", "true", "pytorch_pred", "pred", "confidence", "app_label"]
    fields += [f"{s}_ms" for s in STAGES] + [f"server_{s}_ms" for s in SERVER]
    with open(f"{out}/requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    with open(f"{out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
