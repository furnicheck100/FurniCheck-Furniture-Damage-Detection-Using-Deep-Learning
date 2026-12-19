"""FurniCheck — publication heatmap-only export of the original M4 Grad-CAM audit.

Runs the same locked CPU audit and preserves the original checks. Exports only
standalone 224x224 normalized saliency maps (no photographs, overlays or masks)
for all eight historical chair false negatives and one historical true positive
per category, selected by the original fixed hash rule. No model training or
threshold changes. Only run on your own trusted artifacts.

Upload the gradcam_heatmaps_only.zip file after the run completes.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import sys
from datetime import datetime
import zipfile
from collections import Counter

sys.dont_write_bytecode = True
SIZE = 224
SEED = 42
CATEGORIES = ("chair", "sofa", "table")
OUTCOMES = ("TP", "TN", "FP", "FN")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def parse_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def write_csv(path, rows):
    require(bool(rows), f"No rows for {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Prepared:
    """Read either original extracted preprocessing directory or original ZIP."""
    def __init__(self, source):
        self.source = Path(source).resolve()
        self.z = None
        if self.source.is_dir():
            if (self.source / "metadata.csv").is_file():
                self.base = self.source
            else:
                found = sorted(self.source.rglob("metadata.csv"))
                require(len(found) == 1,
                        f"Expected one metadata.csv under {self.source}; found {len(found)}")
                self.base = found[0].parent
        elif self.source.is_file() and zipfile.is_zipfile(self.source):
            self.z = zipfile.ZipFile(self.source)
            self.members = {n.replace("\\", "/"): n for n in self.z.namelist()}
            found = [n for n in self.members if PurePosixPath(n).name == "metadata.csv"
                     and "__MACOSX" not in n]
            require(len(found) == 1, f"Expected one metadata.csv in ZIP; found {len(found)}")
            self.base = PurePosixPath(found[0]).parent
        else:
            raise FileNotFoundError(f"Preprocessed folder or ZIP not found: {source}")

    def read(self, rel):
        rel = PurePosixPath(str(rel).replace("\\", "/"))
        require(not rel.is_absolute() and ".." not in rel.parts,
                f"Unsafe preprocessing path: {rel}")
        if self.z:
            key = str(self.base / rel)
            require(key in self.members, f"Missing ZIP member: {key}")
            return self.z.read(self.members[key])
        return (self.base / str(rel)).read_bytes()

    def close(self):
        if self.z:
            self.z.close()


def verify_run(root):
    root = root.resolve()
    lock_path = root / "configs" / "locked_config.json"
    lock = read_json(lock_path)
    fingerprint = hashlib.sha256(json.dumps(
        {k: v for k, v in lock.items() if k != "lock_sha256"},
        sort_keys=True, default=str).encode()).hexdigest()
    require(fingerprint == lock["lock_sha256"], "Locked configuration hash mismatch.")
    cfg = read_json(root / "configs" / "deployment_config.json")
    require(lock["deployment_model"] == cfg["deployment_model"] == "M4",
            "Original deployment was expected to be notebook M4. Stop and inspect the configuration.")
    require(cfg["model_kind"] == "student", "Expected original MobileNetV3 student.")
    rel = f"models/students/{lock['distillation']['m4_tag']}.pt"
    require(cfg["student"]["weights"].replace("\\", "/") == rel,
            "Deployment and locked student checkpoint paths disagree.")
    expected = {k.replace("\\", "/"): v for k, v in lock["artifact_sha256"].items()}[rel]
    require(sha(root / rel) == expected, "Original M4 checkpoint hash mismatch.")
    require(cfg["calibration"] == lock["calibration"] and
            cfg["thresholds"] == lock["thresholds"],
            "Deployment calibration or thresholds differ from the locked configuration.")
    pred_path = root / "predictions" / "test_predictions.csv"
    inference_path = root / "inference" / "furniture_inference.py"
    pre_path = root / "inference" / "furniture_preprocessing.py"
    for p in (pred_path, inference_path, pre_path):
        require(p.is_file(), f"Missing original file: {p}")
    provenance = {
        "root": str(root), "lock_sha256": fingerprint,
        "checkpoint": rel, "checkpoint_sha256": expected,
        "model": "M4 (notebook ID; report M2, selected distilled MobileNetV3-Large)",
        "inference_code_sha256": sha(inference_path),
        "preprocessing_code_sha256": sha(pre_path),
        "original_predictions_sha256": sha(pred_path),
        "calibration": cfg["calibration"], "thresholds": cfg["thresholds"],
    }
    print(f"Verified original locked checkpoint: {rel}")
    return cfg, provenance, parse_csv(pred_path.read_bytes())


def verify_dataset(pre, original):
    meta_bytes = pre.read("metadata.csv")
    meta = parse_csv(meta_bytes)
    require(len(meta) == 1500 and len({r["image_id"] for r in meta}) == 1500,
            "Preprocessing metadata must have the original 1,500 unique photos.")
    require(Counter(r["split"] for r in meta) == {"train": 1050, "val": 228, "test": 222},
            "Original train/validation/test counts do not match.")
    require(Counter(int(r["label"]) for r in meta) == {0: 749, 1: 751},
            "Original binary label counts do not match.")
    for r in meta:
        require(r["condition"] == ("damaged" if int(r["label"]) == 1 else "good")
                and r["category"] in CATEGORIES, "Metadata label/category mismatch.")
    test = sorted((r for r in meta if r["split"] == "test"), key=lambda r: r["image_id"])
    by_id = {r["image_id"]: r for r in original}
    require(len(original) == len(by_id) == 222 and set(by_id) == {r["image_id"] for r in test},
            "Original prediction IDs do not match the original test metadata.")
    for r in test:
        orig = by_id[r["image_id"]]
        require(int(orig["label"]) == int(r["label"]) and orig["category"] == r["category"],
                f"Original prediction metadata mismatch for {r['image_id']}.")
    print("Verified test metadata and saved prediction IDs: 222/222.")
    return test, by_id, hashlib.sha256(meta_bytes).hexdigest()


def setup(threads):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    missing = [m for m in ("torch", "torchvision", "numpy", "PIL")
               if importlib.util.find_spec(m) is None]
    require(not missing, f"Missing dependencies: {', '.join(missing)}. Use your benchmark Python environment.")
    import torch
    import torchvision
    import numpy as np
    import PIL
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    print(f"Python {platform.python_version()}, torch {torch.__version__}, torchvision {torchvision.__version__}; CPU")
    return torch, np, {"python": platform.python_version(), "torch": torch.__version__,
           "torchvision": torchvision.__version__, "numpy": np.__version__,
           "pillow": PIL.__version__, "device": "cpu", "intraop_threads": threads,
           "interop_threads": 1}


def read_photo(pre, row, np):
    from PIL import Image
    blob = pre.read(row["path_224"])
    with Image.open(io.BytesIO(blob)) as im:
        require(im.size == (SIZE, SIZE) and im.mode == "RGB",
                f"Not original prepared RGB 224-square image: {row['image_id']}")
        arr = np.asarray(im).copy()
    x0, y0, x1, y1 = [int(row[f"content_{c}_224"]) for c in ("x0", "y0", "x1", "y1")]
    require(0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE, "Invalid content box.")
    mask = np.ones((SIZE, SIZE), dtype=bool)
    mask[y0:y1, x0:x1] = False
    frac = float(mask.mean())
    require(abs(frac - float(row["pad_fraction_224"])) <= 1e-6,
            f"Padding geometry disagrees with metadata: {row['image_id']}")
    require(not mask.any() or bool((arr[mask] == np.array([127,127,127])).all()),
            f"Padding pixels disagree with training configuration: {row['image_id']}")
    return arr, mask, hashlib.sha256(blob).hexdigest()


def import_original(root):
    sys.path.insert(0, str(root / "inference"))
    import furniture_inference as fi
    require(Path(fi.__file__).resolve() == (root / "inference" / "furniture_inference.py").resolve(),
            "Unexpected inference module imported.")
    return fi


def compute_cam(net, arr, torch, np):
    """Grad-CAM for a single binary logit z (damage) and -z (good).

    Hook the final spatial backbone stage, not the pooled classifier output.
    One backward gradient yields both class-target maps. Because this network
    has a GAP + linear head, this also agrees with positive class-activation
    mapping up to scale. We never update parameters.
    """
    import torch.nn.functional as F
    activation = []
    handle = net.features[-1].register_forward_hook(lambda _m, _i, o: activation.append(o))
    try:
        # Required even for a frozen backbone; the input builds the graph.
        x = torch.from_numpy(arr.copy()).permute(2,0,1).unsqueeze(0).float().div(255.0)
        x.requires_grad_(True)
        with torch.enable_grad():
            z = net(x).reshape(-1)[0]
            require(len(activation) == 1 and activation[0].ndim == 4,
                    "Expected one spatial feature tensor.")
            a = activation[0]
            g = torch.autograd.grad(z, a, retain_graph=False, create_graph=False)[0]
            # Use the sign of the logit for the two classes, then ReLU.
            signed = (g.mean(dim=(2,3), keepdim=True) * a).sum(dim=1, keepdim=True)
            cams = []
            for target in (signed, -signed):
                positive = F.relu(target)
                up = F.interpolate(positive, size=(SIZE,SIZE),
                                   mode="bilinear", align_corners=False)[0,0].detach().cpu().numpy()
                require(bool(np.isfinite(up).all()), "Non-finite Grad-CAM.")
                cams.append(up / up.max() if float(up.max()) > 0 else np.zeros_like(up))
            return float(z.detach()), cams[0], cams[1], tuple(a.shape[1:])
    finally:
        handle.remove()


def padding_share(cam, mask):
    total = float(cam.sum())
    return float(cam[mask].sum()/total) if total > 0 else None


def save_standalone(path, cam, np):
    """Save actual normalized saliency only; image pixels never enter this function."""
    from PIL import Image
    require(cam.shape == (SIZE, SIZE), "Unexpected heatmap shape.")
    require(bool(np.isfinite(cam).all()), "Non-finite saliency.")
    quantized = np.rint(np.clip(cam, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(quantized).save(path, format="PNG")
    return sha(path)


def select_examples(rows):
    def rank(r):
        return hashlib.sha256(f"{SEED}|{r['image_id']}".encode()).hexdigest()
    chosen=[]
    for category in CATEGORIES:
        for outcome in ("TP","TN","FP","FN"):
            subset=sorted((r for r in rows if r["category"]==category and r["saved_outcome"]==outcome),key=rank)
            if subset:
                chosen.append(subset[0])
    return chosen


def summary_rows(rows, np):
    groups=[("all",rows)]
    groups += [(f"category:{c}", [r for r in rows if r["category"]==c]) for c in CATEGORIES]
    groups += [(f"outcome:{c}", [r for r in rows if r["outcome"]==c]) for c in OUTCOMES]
    output=[]
    for name,rs in groups:
        if not rs:
            continue
        def med(key):
            values=[r[key] for r in rs if r[key] is not None]
            return float(np.median(values)) if values else None
        output.append({"group":name,"n":len(rs),
             "median_padding_area_fraction":med("padding_fraction"),
             "median_damage_cam_padding_mass_fraction":med("damage_cam_padding_mass"),
             "median_good_cam_padding_mass_fraction":med("good_cam_padding_mass"),
             "zero_damage_maps":sum(r["damage_cam_padding_mass"] is None for r in rs),
             "zero_good_maps":sum(r["good_cam_padding_mass"] is None for r in rs)})
    return output


def run(args):
    root=Path(args.root).resolve()
    pre=Prepared(args.preprocessed)
    try:
        cfg,provenance,original=verify_run(root)
        test,saved,meta_hash=verify_dataset(pre,original)
        torch,np,versions=setup(args.threads)
        fi=import_original(root)
        if args.check:
            # Inspect file integrity without generating any test heatmaps.
            read_photo(pre,test[0],np)
            print("CHECK PASSED. Run again without --check to generate heatmaps. No model training.")
            return
        # Create new timestamped output; do not overwrite training or preprocessing.
        base=Path(args.output).resolve()
        require(base != root and root not in base.parents, "Output must be outside the training run.")
        require(not pre.source.is_dir() or (base != pre.source and pre.source not in base.parents),
                "Output must be outside the preprocessed dataset.")
        predictor=fi.FurniturePredictor(root,device="cpu",cfg=cfg)
        net=predictor.net
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        require(sum(p.numel() for p in net.parameters())==2_972_913,
                "Original MobileNetV3 parameter count differs.")
        out=base/("gradcam_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
        out.mkdir(parents=True,exist_ok=False)
        maps_dir=out/"standalone_heatmaps";maps_dir.mkdir()
        candidate_maps={}
        payload=[]
        max_diff=0.0
        max_cpu_cam_diff=0.0
        max_prob_diff=0.0
        for i,r in enumerate(test,1):
            arr,mask,img_hash=read_photo(pre,r,np)
            z,damage,good,shape=compute_cam(net,arr,torch,np)
            orig=saved[r["image_id"]]
            old_z=float(orig["logit_M4"])
            diff=abs(z-old_z)
            max_diff=max(max_diff,diff)
            # The saved logits use original GPU batched evaluation (128 images).
            # Notebook cell 56 explicitly documents batch-size-dependent differences
            # under cuDNN TF32. Do not mistake numerical drift for altered weights.
            # Check the Grad-CAM forward against the original inference function
            # on the identical CPU, batch-one input, and preserve ALL differences
            # against the historical predictions as audit data.
            batch={SIZE:torch.from_numpy(arr.copy()).permute(2,0,1).unsqueeze(0)}
            cpu_z=float(predictor.logits_from_tensors(batch)[0])
            cpu_cam_diff=abs(z-cpu_z)
            max_cpu_cam_diff=max(max_cpu_cam_diff,cpu_cam_diff)
            require(math.isclose(z,cpu_z,abs_tol=0.0001,rel_tol=0.0001),
                    f"Grad-CAM forward does not match CPU batch-one inference for {r['image_id']}: {z} vs {cpu_z}.")
            prob=float(fi.apply_calibration(z,cfg["calibration"]))
            old_prob=float(orig["prob_M5_calibrated"])
            prob_diff=abs(prob-old_prob)
            max_prob_diff=max(max_prob_diff,prob_diff)
            require(math.isfinite(z) and math.isfinite(prob),"Nonfinite prediction.")
            threshold=float(cfg["thresholds"]["classification"])
            predicted=int(prob>=threshold)
            saved_predicted=int(old_prob>=threshold)
            actual=int(r["label"])
            referral=str(fi.decide(prob,cfg["thresholds"]["t_low"],cfg["thresholds"]["t_high"],threshold))
            saved_referral=orig["decision_M5"]
            outcome=("TP" if actual else "FP") if predicted else ("FN" if actual else "TN")
            saved_outcome=("TP" if actual else "FP") if saved_predicted else ("FN" if actual else "TN")
            row={"image_id":r["image_id"],"category":r["category"],"split":"test",
                 "actual":"Damaged" if actual else "Good",
                 "prediction":"Damaged" if predicted else "Good",
                 "outcome":outcome,"referral":referral,"raw_logit":z,
                 "cpu_reference_logit":cpu_z,"abs_cpu_cam_logit_diff":cpu_cam_diff,
                 "saved_logit":old_z,"abs_logit_diff":diff,"p_damaged":prob,
                 "saved_p_damaged":old_prob,"abs_prob_diff":prob_diff,
                 "saved_prediction":"Damaged" if saved_predicted else "Good",
                 "saved_outcome":saved_outcome,"saved_referral":saved_referral,
                 "same_binary_prediction":predicted==saved_predicted,
                 "same_referral":referral==saved_referral,
                 "prepared_sha256":img_hash,"padding_fraction":float(mask.mean()),
                 "damage_cam_padding_mass":padding_share(damage,mask),
                 "good_cam_padding_mass":padding_share(good,mask),
                 "feature_shape":"x".join(map(str,shape))}
            payload.append(row)
            # Keep only saliency arrays in memory for eligible publication examples.
            if saved_outcome == "TP" or (saved_outcome == "FN" and row["category"] == "chair"):
                candidate_maps[row["image_id"]] = (damage.copy(), good.copy())
            if i%20==0 or i==len(test):
                print(f"[{i}/{len(test)}] CPU Grad-CAM forward verified; historical differences recorded.")
        write_csv(out/"gradcam_per_image.csv",payload)
        write_csv(out/"padding_attention_summary.csv",summary_rows(payload,np))
        selected=select_examples(payload)
        write_csv(out/"selected_example_ids.csv",selected)
        publish = [r for r in selected if r["saved_outcome"] == "TP"]
        publish += [r for r in payload if r["category"] == "chair" and r["saved_outcome"] == "FN"]
        require(len(publish) == 11, f"Expected 3 category TPs and 8 chair FNs, found {len(publish)}")
        require({r["category"] for r in publish if r["saved_outcome"] == "TP"} == set(CATEGORIES),
                "Missing a category true positive.")
        manifest = []
        for row in publish:
            ident = row["image_id"]
            damage, good = candidate_maps[ident]
            entry = {"image_id": ident, "category": row["category"],
                     "saved_outcome": row["saved_outcome"],
                     "cpu_outcome": row["outcome"],
                     "saved_p_damaged": row["saved_p_damaged"],
                     "cpu_p_damaged": row["p_damaged"],
                     "saved_referral": row["saved_referral"],
                     "padding_fraction": row["padding_fraction"],
                     "damage_cam_padding_mass": row["damage_cam_padding_mass"],
                     "good_cam_padding_mass": row["good_cam_padding_mass"]}
            for target, cam in (("damage", damage), ("good", good)):
                filename = f"{ident}_{target}.png"
                entry[target+"_file"] = "standalone_heatmaps/"+filename
                entry[target+"_sha256"] = save_standalone(maps_dir/filename, cam, np)
            manifest.append(entry)
        write_csv(out/"heatmap_manifest.csv", manifest)
        stats={"status":"completed","n":len(payload),"outcome_counts":dict(Counter(r["outcome"] for r in payload)),
             "chair_missed_damage":sum(r["category"]=="chair" and r["outcome"]=="FN" for r in payload),
             "saved_outcome_counts":dict(Counter(r["saved_outcome"] for r in payload)),
             "saved_chair_missed_damage":sum(r["category"]=="chair" and r["saved_outcome"]=="FN" for r in payload),
             "binary_prediction_agreement_count":sum(r["same_binary_prediction"] for r in payload),
             "referral_agreement_count":sum(r["same_referral"] for r in payload),
             "max_abs_cpu_cam_logit_difference":max_cpu_cam_diff,
             "max_abs_saved_probability_difference":max_prob_diff,
             "mean_abs_saved_logit_difference":float(np.mean([r["abs_logit_diff"] for r in payload])),
             "saved_logit_differences_ge_original_5e-3":sum(r["abs_logit_diff"]>=0.005 for r in payload),
             "historical_consistency_note":"Original GPU batch-128 logits are not an exact CPU batch-one reference; notebook cell 56 documents batch-size-dependent differences. Report all numerical and decision differences; Grad-CAM maps are for the CPU batch-one prediction.",
             "max_abs_saved_logit_difference":max_diff,
             "provenance":provenance,"environment":versions,"metadata_sha256":meta_hash,
             "script_sha256":sha(Path(__file__)),"preprocessed_source":str(pre.source),
             "scope":"post-hoc audit of original test split; no new training, threshold changes, or independent-source test",
             "target_layer":"Student.features[-1] (last spatial feature stage)",
             "method":"ReLU(sum_channel(spatial_mean(gradient of z or -z) * activation)); bilinear upsample to 224; per-map max normalization",
             "example_selection":"One row per available category x historical saved binary outcome, smallest SHA-256('42|image_id'); all historical chair false negatives in a separate local sheet",
             "padding_mass":"Sum of nonnegative upsampled map on pixels outside original content box / sum of map; undefined for zero maps. Saliency, not causal or source-independence evidence.",
             "publication_export":"Standalone 8-bit grayscale normalized Grad-CAM arrays; 0 = no positive saliency, 255 = maximum per map; no original photos or overlays. See heatmap_manifest.csv."}
        write_json(out/"gradcam_summary.json",stats)
        report=out/"gradcam_heatmaps_only.zip"
        with zipfile.ZipFile(report,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in ("gradcam_per_image.csv","padding_attention_summary.csv","selected_example_ids.csv","gradcam_summary.json","heatmap_manifest.csv"):
                z.write(out/name,arcname=name)
            for image_path in sorted(maps_dir.glob("*.png")):
                z.write(image_path,arcname="standalone_heatmaps/"+image_path.name)
        print("\nAgreement with original batched predictions:",
              f"{stats['binary_prediction_agreement_count']}/{len(payload)} binary,",
              f"{stats['referral_agreement_count']}/{len(payload)} referral; ",
              f"maximum probability difference {max_prob_diff:.6f}")
        print("\nGRAD-CAM COMPLETE.")
        print(f"Results folder: {out}")
        print(f"HEATMAP-ONLY ZIP: {report}")
        print("22 standalone saliency maps for 11 examples; no original photo pixels or overlays exported.")
        print("Upload gradcam_heatmaps_only.zip for the report update.")
    finally:
        pre.close()


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root",required=True,help="Original locked training run directory")
    p.add_argument("--preprocessed",required=True,help="Original preprocessed folder or ZIP")
    p.add_argument("--output",default="FurniCheck_GradCAM_Heatmaps_Only",help="Separate output folder")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--check",action="store_true",help="Verify inputs and dependencies only")
    args=p.parse_args()
    try:
        require(args.threads>=1,"Threads must be positive.")
        run(args)
    except Exception as exc:
        print(f"GRAD-CAM STOPPED: {exc}",file=sys.stderr)
        print("Do not retrain or alter the locked artifacts. Send this error for help.",file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
