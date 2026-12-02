"""Package small v4 evidence and build an image/patch montage from fixed examples."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

V4 = Path(__file__).resolve().parent
RUN = V4 / "run"
MODEL_NAMES = ("base", "self_DTD", "public_MNIST")


def jsonfile(path):
    return json.loads(path.read_text(encoding="utf-8"))


def montage():
    from PIL import Image, ImageDraw, ImageFont
    from torchvision import transforms

    from capture import dataset_objects

    rows = []
    selection = jsonfile(RUN / "causal_summary.json")["entries"]
    for item in selection:
        if item["status"] != "completed":
            continue
        with (RUN / "groups" / item["model"] / "annotations.csv").open() as stream:
            rows.extend(r for r in csv.DictReader(stream) if r["group"] in item["sources"])
    if not rows:
        return None
    data, _ = dataset_objects()
    ncol = 4
    cell_w, cell_h = 237, 246
    width, height = ncol * cell_w + 40, ((len(rows)+3)//4) * cell_h + 103
    canvas = Image.new("RGB", (width,height), "#f6f8fa")
    f = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(f, 15) if Path(f).exists() else ImageFont.load_default()
    title = ImageFont.truetype(b, 25) if Path(b).exists() else font
    text = ImageDraw.Draw(canvas)
    text.text((20,13), "Confirmation examples for selected source groups", "#192938", font=title)
    text.text((20,52), "Top image by sampled group response · outline marks its highest sampled Patch Token", "#435163", font=font)
    rsz = transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC)
    crop = transforms.CenterCrop(224)
    for i,row in enumerate(rows):
        x, y = 20+(i%ncol)*cell_w, 83+(i//ncol)*cell_h
        item, label = data[row["task"]][int(row["top_sample_id"])]
        assert int(label) == int(row["top_sample_label"])
        pic = crop(rsz(item.convert("RGB"))).resize((180,180),Image.Resampling.LANCZOS)
        canvas.paste(pic,(x,y))
        token = int(row["top_token"])
        if token>0:
            sy,sx=divmod(token-1,14)
            size=180/14
            text.rectangle((x+sx*size,y+sy*size,x+(sx+1)*size,y+(sy+1)*size),outline="#fbb127",width=3)
        text.text((x,y+184),f"{row['model']} · {row['group']}", "#192938", font=font)
        info=f"{row['task']} #{row['top_sample_id']} · " + (f"Patch {token}" if token else "CLS")
        text.text((x,y+205),info,"#435163",font=font)
    path=RUN/"group_examples.png"
    canvas.save(path)
    return path


def refresh_transfer():
    transferred = []
    for model in MODEL_NAMES:
        with (RUN / f"readout_part_{model}.csv").open() as stream:
            transferred.extend(csv.DictReader(stream))
    public = [r for r in transferred if r["model"] == r["group_source_model"] == "public_MNIST"]
    assert len(public) == 12 and {r["task"] for r in public} == {"DTD", "MNIST"}
    assert all(r["n"] == "20" for r in public)
    path = RUN / "task_readout_transfer.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, transferred[0])
        writer.writeheader()
        writer.writerows(transferred)
    temp.replace(path)
    path = RUN / "causal_summary.json"
    summary = jsonfile(path)
    summary["missing_transfer"] = []
    summary["memory_strategy"] = ("Native causal interventions use torch. Public cross-task readout "
                                  "resumes the torch layer-7 checkpoint with NumPy and validates the "
                                  "unperturbed sentinel embedding against the C1 capture.")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temp.replace(path)


def main(reuse_montage=False, refresh=False):
    if refresh:
        refresh_transfer()
    path=V4/"evidence.zip"
    manifest = {"entries":{}}
    generated = RUN / "group_examples.png" if reuse_montage else montage()
    output_paths = [RUN/"samples.json", RUN/"causal_splits.json", RUN/"causal_summary.json",
                    RUN/"task_readout_transfer.csv", RUN/"geometry_summary.json",
                    RUN/"geometry_comparison.csv", RUN/"group_support.csv", RUN/"cross_model_overlap.csv"]
    if generated:
        output_paths.append(generated)
    for model in MODEL_NAMES:
        output_paths.extend([RUN/model/"done.json"])
        sub=RUN/"groups"/model
        output_paths.extend([sub/"done.json",sub/"groups.json",sub/"layer_summary.csv",sub/"annotations.csv"])
    output_paths.extend(sorted((RUN/"causal").glob("*/*.csv")))
    source_paths=[V4/name for name in ("capture.py","groups.py","causal.py","public_stream.py","replay_numpy.py","export.py")]
    logs=[p for p in sorted(V4.glob("*.log")) if p.stat().st_size>0]
    tmp=path.with_suffix(".tmp")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for prefix,paths in (("data/",output_paths),("code/",source_paths),("logs/",logs)):
            for p in paths:
                if not p.exists():
                    continue
                name=prefix+str(p.relative_to(RUN) if prefix=="data/" else p.name)
                payload=p.read_bytes()
                manifest["entries"][name]=hashlib.sha256(payload).hexdigest()
                archive.writestr(name,payload,compress_type=ZIP_STORED if p.suffix==".png" else ZIP_DEFLATED)
        archive.writestr("transfer_hashes.json",json.dumps(manifest,indent=2))
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
    tmp.replace(path)
    print(path,path.stat().st_size)


if __name__=="__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reuse-montage", action="store_true")
    p.add_argument("--refresh-transfer", action="store_true")
    args = p.parse_args()
    main(args.reuse_montage, args.refresh_transfer)
