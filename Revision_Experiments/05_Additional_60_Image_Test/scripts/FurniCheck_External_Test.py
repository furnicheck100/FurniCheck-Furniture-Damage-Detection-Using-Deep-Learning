"""FurniCheck Comment 6 -- frozen-checkpoint out-of-distribution evaluation.

The synthetic test is supplementary robustness evidence, NOT an independent
real-photograph test. No model training, threshold fitting, or original
artifact edits. Run --check first. Use only trusted local model artifacts.
"""
import argparse, csv, gc, hashlib, importlib.util, io, json, math, os, platform, sys, zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
sys.dont_write_bytecode = True
NAMES = ("M0", "M1", "M2", "M3", "M4")
LABELS = {
    "M0":"DINOv2-Base + LR", "M1":"DINOv2 + CLIP concatenation + LR",
    "M2":"DINOv2 + CLIP adaptive fusion", "M3":"MobileNetV3-Large (frozen, no KD)",
    "M4":"MobileNetV3-Large (frozen, KD)", "M5":"M4 + uncertainty-aware referral",
}
EXPECTED_PARAMS={"M0":86582017,"M1":172775169,"M2":172904899,"M3":2972913,"M4":2972913}
LOCK_SHA="9dbac75c19272febf67524f051a46c59e7c03ab1c43be4aac93dc56e39041d8d"
CATEGORIES=("chair","sofa","table")
CLASSES=("good","damaged")
EXTENSIONS={".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_locked_models(root, verify=True):
    # The exact mapping used in notebook Section 8:
    # M2 uses the final M1 DINO resolution and representation.
    for rel in ("configs/locked_config.json", "configs/training_config.json",
                "inference/furniture_inference.py", "inference/furniture_preprocessing.py"):
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Missing required file: {root / rel}")
    lock = read_json(root / "configs/locked_config.json")
    config = read_json(root / "configs/training_config.json")
    payload = {k: v for k, v in lock.items() if k != "lock_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    if digest != lock.get("lock_sha256"):
        raise ValueError("Locked configuration SHA-256 mismatch. Stop: do not retrain or recreate the lock.")
    base = lock["baseline_selection"]
    kd = lock["distillation"]
    dummy = {"dino_ckpt": config["dino_ckpt"], "clip_ckpt": config["clip_ckpt"]}
    def teacher(kind, selection, use_clip, artifact):
        return dict(model_kind=kind, teacher=dict(
            res=int(selection["res"]), rep=selection["rep"], use_clip=use_clip,
            artifact=artifact, **dummy))
    specs = {
        "M0": teacher("lr", base["M0"], False, "models/M0_lr.joblib"),
        "M1": teacher("lr", base["M1"], True, "models/M1_lr.joblib"),
        "M2": teacher("fusion", base["M1"], True, "models/M2_fusion.pt"),
        "M3": dict(model_kind="student", student=dict(weights=f"models/students/{kd['m3_tag']}.pt")),
        "M4": dict(model_kind="student", student=dict(weights=f"models/students/{kd['m4_tag']}.pt")),
    }
    hashes = {}
    for model, spec in specs.items():
        rel = spec["student"]["weights"] if spec["model_kind"] == "student" else spec["teacher"]["artifact"]
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"{model}: missing {path}")
        expected = lock["artifact_sha256"].get(rel)
        if not expected:
            # Tolerate Windows-style slashes in the recorded lock key, not absent hashes.
            expected = next((v for k, v in lock["artifact_sha256"].items()
                             if k.replace("\\", "/") == rel), None)
        if not expected:
            raise ValueError(f"{model}: artifact hash absent in locked configuration")
        if verify:
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"{model}: checkpoint hash mismatch: {path}")
        hashes[model] = {"artifact": rel, "sha256": expected}
    return specs, hashes, digest




def require(condition,message):
    if not condition: raise ValueError(message)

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



def setup(threads, allow_download):
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]=str(threads)
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    if not allow_download:
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
    missing=[m for m in ("torch","torchvision","transformers","numpy","PIL","joblib","sklearn","threadpoolctl") if importlib.util.find_spec(m) is None]
    require(not missing, f"Missing dependencies: {', '.join(missing)}; use your original benchmark environment.")
    import torch, numpy as np, torchvision, transformers, sklearn, PIL
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    print(f"Python {platform.python_version()}, torch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
    return torch,np,{"python":platform.python_version(),"torch":str(torch.__version__),
                    "torchvision":torchvision.__version__,"transformers":transformers.__version__,
                    "sklearn":sklearn.__version__,"numpy":np.__version__,"pillow":PIL.__version__}


def verify_original(root,pre):
    specs,hashes,digest=read_locked_models(root)
    require(digest==LOCK_SHA,"This is not the original run previously audited for FurniCheck.")
    lock=read_json(root/"configs"/"locked_config.json")
    deploy=read_json(root/"configs"/"deployment_config.json")
    require(lock["deployment_model"]==deploy["deployment_model"]=="M4", "Original M4 deployment mismatch.")
    require(deploy["student"]["weights"].replace("\\","/")==hashes["M4"]["artifact"],"Deployment checkpoint mismatch.")
    require(deploy["thresholds"]==lock["thresholds"] and deploy["calibration"]==lock["calibration"],"Deployment configuration differs from locked thresholds/calibration.")
    t=deploy["thresholds"]
    require(all(math.isclose(float(t[k]), v,abs_tol=1e-9) for k,v in (("classification",.48),("t_low",.19),("t_high",.59))), "Unexpected original thresholds.")
    require(deploy["calibration"]["method"]=="none","Expected locked no-calibration-transform deployment.")
    metadata=list(csv.DictReader(io.StringIO(pre.read("metadata.csv").decode("utf-8-sig"))))
    require(len(metadata)==1500 and len({r["image_id"] for r in metadata})==1500,"Incorrect original dataset metadata.")
    require(Counter(r["split"] for r in metadata)=={"train":1050,"val":228,"test":222},"Original split count mismatch.")
    require(all(r["image_id"]=="img_"+r["sha256"][:16] and int(r["label"])==int(r["condition"]=="damaged") and r["category"] in CATEGORIES for r in metadata),"Original metadata mismatch.")
    pred_path=root/"predictions"/"test_predictions.csv"
    pred=read_csv(pred_path)
    byid={r["image_id"]:r for r in metadata if r["split"]=="test"}
    require(len(pred)==222 and len({r["image_id"] for r in pred})==222 and set(byid)=={r["image_id"] for r in pred},"Original saved test IDs mismatch.")
    require(all(r["category"]==byid[r["image_id"]]["category"] and int(r["label"])==int(byid[r["image_id"]]["label"]) for r in pred),"Original saved test labels mismatch.")
    pre_bytes=pre.read("furniture_preprocessing.py")
    require(hashlib.sha256(pre_bytes).hexdigest()==sha256_file(root/"inference"/"furniture_preprocessing.py"),"Preprocessing module differs from original preprocessing.")
    provenance=dict(lock_sha256=digest,model_artifacts=hashes,thresholds=t,calibration=deploy["calibration"],
        pre_metadata_sha256=hashlib.sha256(pre.read("metadata.csv")).hexdigest(),
        pre_config_sha256=hashlib.sha256(pre.read("preprocessing_config.json")).hexdigest(),
        original_predictions_sha256=sha256_file(pred_path),
        preprocessing_module_sha256=sha256_file(root/"inference"/"furniture_preprocessing.py"),
        inference_module_sha256=sha256_file(root/"inference"/"furniture_inference.py"))
    print("Verified original locked M0-M4 artifacts, M5 configuration, and 1,500 metadata rows.")
    return specs,deploy,metadata,pred,provenance


def image_fingerprints(img, np):
    """Decoded pixel SHA and approximate 64-bit dHash; dHash is a flag, not proof."""
    from PIL import Image
    a=np.asarray(img.convert("RGB"),dtype=np.uint8)
    exact=hashlib.sha256(a.tobytes()).hexdigest()
    small=np.asarray(img.convert("L").resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    bits=(small[:,1:]>small[:,:-1]).reshape(-1)
    dh=0
    for b in bits: dh=(dh<<1)|int(b)
    return exact,dh


def audit_dataset(external,pre,meta,fp,np,expected):
    from PIL import Image
    external=external.resolve()
    require(external.is_dir(),f"External folder does not exist: {external}")
    groups={(c,l):[] for c in CATEGORIES for l in CLASSES}
    for f in sorted(external.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in EXTENSIONS: continue
        rel=f.relative_to(external)
        require(len(rel.parts)==3 and (rel.parts[0].lower(),rel.parts[1].lower()) in groups,
                f"Unexpected image location: {rel}; expected category/condition/file.")
        groups[(rel.parts[0].lower(),rel.parts[1].lower())].append(f)
    for (c,l),files in groups.items():
        print(f"  {c:6s} {l:7s}: {len(files)}")
        require(len(files)>0 and (expected==0 or len(files)==expected),
                f"Expected {expected or 'at least 1'} images in {c}/{l}, got {len(files)}.")
    original_hashes={r["sha256"]:r for r in meta}
    old_pixels={}; old_hashes=[]
    print("Checking original 224px images for exact decoded matches and approximate near matches...")
    for i,r in enumerate(meta,1):
        with Image.open(io.BytesIO(pre.read(r["path_224"]))) as im:
            require(im.size==(224,224),f"Unexpected original prepared size: {r['image_id']}")
            ex,dh=image_fingerprints(im,np)
        old_pixels.setdefault(ex,[]).append(r["image_id"])
        old_hashes.append((dh,r["image_id"]))
        if i%500==0:print(f"  {i}/{len(meta)} checked",flush=True)
    data=[]; entries=[]; candidates=[]; exact_issues=[]
    for (c,l),files in groups.items():
        for f in files:
            rel=f.relative_to(external).as_posix()
            raw=f.read_bytes(); h=hashlib.sha256(raw).hexdigest()
            # Exact original preprocessing, from the locked run. No resizing by our script.
            canvases,_=fp.preprocess_image(raw,(224,448))
            require(set(canvases)=={224,448},f"Unexpected preprocessing sizes: {rel}")
            im=canvases[224]
            if not isinstance(im,Image.Image): im=Image.fromarray(np.asarray(im))
            require(im.size==(224,224) and im.mode=="RGB",f"Incorrect prepared image: {rel}")
            for size in (224,448):
                a=np.asarray(canvases[size])
                require(a.shape==(size,size,3) and a.dtype==np.uint8,f"Incorrect prepared tensor: {rel} at {size}")
            ex,dh=image_fingerprints(im,np)
            if h in original_hashes:exact_issues.append(f"{rel} raw SHA matches {original_hashes[h]['image_id']}")
            if ex in old_pixels:exact_issues.append(f"{rel} prepared pixels match {','.join(old_pixels[ex])}")
            for prev in entries:
                if h==prev["sha256"] or ex==prev["prepared_pixel_sha256"]:
                    exact_issues.append(f"{rel} duplicates {prev['relative_path']}")
                distance=(dh^int(prev["dhash_224"],16)).bit_count()
                if distance<=4:candidates.append(dict(external_path=rel,compared_to=prev["relative_path"],comparison="within_new_set",dhash_distance=distance))
            for old_dh,old_id in old_hashes:
                distance=(dh^old_dh).bit_count()
                if distance<=4:candidates.append(dict(external_path=rel,compared_to=old_id,comparison="original_dataset",dhash_distance=distance))
            # Store prepared data in memory; no originals copied to the output.
            data.append({s:np.asarray(canvases[s]).copy() for s in (224,448)})
            entries.append(dict(image_id="ext_"+h[:16],relative_path=rel,category=c,condition=l,label=int(l=="damaged"),sha256=h,prepared_pixel_sha256=ex,dhash_224=f"{dh:016x}"))
    if exact_issues:
        print("Exact duplicate evidence:")
        for item in exact_issues:print(" ",item)
        raise ValueError("Exact duplicate(s) found. Review and replace before recertifying the dataset; no inference occurred.")
    require(len({r["image_id"] for r in entries})==len(entries),"Duplicate external IDs.")
    print(f"Verified {len(entries)} readable images and no exact matches (original raw SHA or prepared pixels).")
    print(f"Approximate dHash flags (distance <= 4): {len(candidates)}; flags require visual review, not automatic removal.")
    for a in candidates[:20]:print("  ",a)
    if len(candidates)>20:print("  Additional flags are in the precheck CSV.")
    return entries,data,candidates


def outdir(base,root,external,pre):
    base=base.resolve()
    for forbidden in [root,external]+([pre.source] if pre.source.is_dir() else []):
        require(base!=forbidden and forbidden not in base.parents,"Output must be outside the original run and all input datasets.")
    base.mkdir(parents=True,exist_ok=True)
    return base


def write_rows(path,rows,fields=None):
    if not rows and fields is None: raise ValueError(f"No rows for {path.name}")
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def infer(entries,data,specs,root,device,torch,np,fi,deploy,batch_size):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=torch.get_num_threads()):
        for model in NAMES:
            print(f"\nEvaluating {model} -- {LABELS[model]}",flush=True)
            gc.collect()
            pred=fi.FurniturePredictor(root,device=device,cfg=deploy if model=="M4" else specs[model])
            mods=([pred.net] if pred.kind=="student" else [pred.dino]+([pred.clip] if pred.clip is not None else [])+([pred.net] if pred.kind=="fusion" else []))
            for m in mods:m.eval()
            params=sum(p.numel() for m in mods for p in m.parameters())
            if pred.kind=="lr":
                lr=pred.pipe.named_steps["logisticregression"];params+=lr.coef_.size+lr.intercept_.size
            require(params==EXPECTED_PARAMS[model],f"{model} parameter count mismatch: {params}")
            with torch.inference_mode():
                for i in range(0,len(entries),batch_size):
                    batch={s:torch.from_numpy(np.stack([a[s] for a in data[i:i+batch_size]])).permute(0,3,1,2).contiguous() for s in pred.sizes}
                    z=np.asarray(pred.logits_from_tensors(batch)).reshape(-1)
                    require(len(z)==len(entries[i:i+batch_size]) and np.isfinite(z).all(),f"{model} invalid logits.")
                    prob=fi.sigmoid(z)
                    for j,(logit,p) in enumerate(zip(z,prob)):
                        row=entries[i+j];row[f"logit_{model}"]=float(logit);row[f"prob_{model}"]=float(p)
                        row[f"pred_{model}_at_050"]=int(p>=.5)
                        if model=="M4":
                            calibrated=float(fi.apply_calibration(float(logit),deploy["calibration"]))
                            t=deploy["thresholds"]
                            row["prob_M5_calibrated"]=calibrated
                            row["pred_M4_at_048"]=int(calibrated>=float(t["classification"]))
                            row["decision_M5"]=str(fi.decide(calibrated,t["t_low"],t["t_high"],t["classification"]))
                    print(f"  {min(i+batch_size,len(entries))}/{len(entries)}",flush=True)
            del pred,mods
            if device=="cuda":torch.cuda.empty_cache()
    return entries


def vector_metrics(y,p,theta,np):
    from sklearn.metrics import roc_auc_score
    yh=p>=theta
    tn=int(((y==0)&~yh).sum());fp=int(((y==0)&yh).sum())
    fn=int(((y==1)&~yh).sum());tp=int(((y==1)&yh).sum())
    ratio=lambda a,b:float(a/b) if b else None
    return dict(n=len(y),accuracy=ratio(tp+tn,len(y)),f1=ratio(2*tp,2*tp+fp+fn),
                auroc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),
                tn=tn,fp=fp,fn=fn,tp=tp)


def selective(y,p,dec,np):
    from sklearn.metrics import roc_auc_score
    good=dec=="Good"; damaged=dec=="Damaged"; accepted=good|damaged
    require(np.all(accepted|np.array([str(d).startswith("Uncertain") for d in dec])),"Unexpected M5 decisions.")
    tn=int(((y==0)&good).sum());fp=int(((y==0)&damaged).sum())
    fn=int(((y==1)&good).sum());tp=int(((y==1)&damaged).sum())
    ng=int(((y==0)&~accepted).sum());nd=int(((y==1)&~accepted).sum())
    n=int(accepted.sum())
    ratio=lambda a,b:float(a/b) if b else None
    return dict(n=len(y),coverage=ratio(n,len(y)),accepted_n=n,referred_n=len(y)-n,
                accepted_accuracy=ratio(tn+tp,n),accepted_f1=ratio(2*tp,2*tp+fn+fp),
                auroc_all_images=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                accepted_tn=tn,accepted_fp=fp,accepted_fn=fn,accepted_tp=tp,referred_good=ng,referred_damaged=nd)


def summarize(rows, name, np):
    y=np.asarray([int(r["label"]) for r in rows]); cats=np.asarray([r["category"] for r in rows])
    results=[];referral=[];confusion=[]
    for sub in ("all",)+CATEGORIES:
        mask=np.ones(len(y),dtype=bool) if sub=="all" else cats==sub
        for m in NAMES:
            p=np.asarray([float(r[f"prob_{m}"]) for r in rows])
            a=vector_metrics(y[mask],p[mask],.5,np)
            result=dict(dataset=name,category=sub,model=m,protocol="binary_0.50",**a)
            results.append(result)
            for lab,neg,pos in [("Good",a["tn"],a["fp"]),("Damaged",a["fn"],a["tp"])]:
                confusion.append(dict(dataset=name,category=sub,model=m,protocol="binary_0.50",actual=lab,predicted_good=neg,predicted_damaged=pos,referred=0))
        p=np.asarray([float(r["prob_M5_calibrated"]) for r in rows])
        a=vector_metrics(y[mask],p[mask],.48,np)
        results.append(dict(dataset=name,category=sub,model="M4",protocol="deployment_0.48",**a))
        for lab,neg,pos in [("Good",a["tn"],a["fp"]),("Damaged",a["fn"],a["tp"])]:
            confusion.append(dict(dataset=name,category=sub,model="M4",protocol="deployment_0.48",actual=lab,predicted_good=neg,predicted_damaged=pos,referred=0))
        dec=np.asarray([r["decision_M5"] for r in rows])
        a=selective(y[mask],p[mask],dec[mask],np)
        referral.append(dict(dataset=name,category=sub,model="M5",**a))
        for lab,neg,pos,rev in [("Good",a["accepted_tn"],a["accepted_fp"],a["referred_good"]),("Damaged",a["accepted_fn"],a["accepted_tp"],a["referred_damaged"])]:
            confusion.append(dict(dataset=name,category=sub,model="M5",protocol="locked_referral",actual=lab,predicted_good=neg,predicted_damaged=pos,referred=rev))
    return results,referral,confusion


def bootstrap_external(rows,name,np,B=2000):
    """Stratified image bootstrap; conditional on fixed weights and this image source."""
    from sklearn.metrics import roc_auc_score
    rng=np.random.default_rng(42)
    y=np.asarray([int(r["label"]) for r in rows]);cat=np.asarray([r["category"] for r in rows])
    groups=[np.where((cat==c)&(y==label))[0] for c in CATEGORIES for label in (0,1)]
    idx=np.concatenate([rng.choice(g,size=(B,len(g)),replace=True) for g in groups],axis=1)
    yy=y[idx]
    out=[]
    def add(m,protocol,k,point,values):
        v=np.asarray(values,dtype=float);v=v[np.isfinite(v)]
        lo,hi=(np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None])
        out.append(dict(dataset=name,model=m,protocol=protocol,metric=k,estimate=point,ci95_low=lo,ci95_high=hi,valid_bootstrap_draws=len(v),bootstrap_draws=B))
    for m,protocol,prob,theta in [(m,"binary_0.50",f"prob_{m}",.5) for m in NAMES]+[("M4","deployment_0.48","prob_M5_calibrated",.48)]:
        p=np.asarray([float(r[prob]) for r in rows]); pp=p[idx];pred=pp>=theta
        tp=((yy==1)&pred).sum(axis=1);fp=((yy==0)&pred).sum(axis=1);fn=((yy==1)&~pred).sum(axis=1)
        point=vector_metrics(y,p,theta,np)
        add(m,protocol,"accuracy",point["accuracy"],(pred==yy).mean(axis=1))
        add(m,protocol,"f1",point["f1"],2*tp/(2*tp+fp+fn))
        # AUC on the stratified resampled images; pair ordering with ties supported.
        auc=[roc_auc_score(yi,pi) for yi,pi in zip(yy,pp)]
        add(m,protocol,"auroc",point["auroc"],auc)
    dec=np.asarray([r["decision_M5"] for r in rows]);p=np.asarray([r["prob_M5_calibrated"] for r in rows],float)
    a=selective(y,p,dec,np);dd=dec[idx];accept=(dd=="Good")|(dd=="Damaged")
    correct=((dd=="Good")&(yy==0))|((dd=="Damaged")&(yy==1));den=accept.sum(axis=1)
    vals=np.divide(correct.sum(axis=1),den,out=np.full(B,np.nan),where=den>0)
    add("M5","locked_referral","coverage",a["coverage"],accept.mean(axis=1))
    add("M5","locked_referral","accepted_accuracy",a["accepted_accuracy"],vals)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=r"D:\Furniture_Damage_Detection_Training\runs\a7f0b042185200cc9ee9255d")
    p.add_argument("--preprocessed",default=r"D:\Furniture_Damage_Detection_Preprocessed")
    p.add_argument("--external",default=r"D:\External_Test")
    p.add_argument("--output",default=r"D:\FurniCheck_External_Test_Results")
    p.add_argument("--source-type",choices=["synthetic","real"],required=True,help="Use synthetic for generated images. Do not mix real and synthetic in one run.")
    p.add_argument("--expected-per-group",type=int,default=10,help="Use 0 to allow varying sizes, but all six groups must have images.")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--check",action="store_true",help="Validate data, duplicate candidates, dependencies and model files without inference.")
    p.add_argument("--ack-near-matches",action="store_true",help="Use only after manually reviewing the printed/precheck CSV candidate matches; no automatic filtering.")
    p.add_argument("--allow-download",action="store_true",help="Only use if official original DINOv2/CLIP weights are not already cached.")
    args=p.parse_args()
    require(args.expected_per_group>=0 and args.batch_size>=1 and args.threads>=1,"Invalid count, batch size or threads.")
    root=Path(args.root).resolve();external=Path(args.external).resolve()
    pre=Prepared(args.preprocessed)
    try:
        torch,np,environment=setup(args.threads,args.allow_download)
        if args.device=="cuda":require(torch.cuda.is_available(),"CUDA requested but not available.")
        specs,deploy,meta,original,provenance=verify_original(root,pre)
        sys.path.insert(0,str(root/"inference"))
        import furniture_inference as fi
        import furniture_preprocessing as fp
        require(Path(fi.__file__).resolve()==root/"inference"/"furniture_inference.py" and Path(fp.__file__).resolve()==root/"inference"/"furniture_preprocessing.py","Unexpected imported inference/preprocessing module.")
        base=outdir(Path(args.output),root,external,pre)
        items,images,flags=audit_dataset(external,pre,meta,fp,np,args.expected_per_group)
        fields=["external_path","compared_to","comparison","dhash_distance"]
        if args.check or (flags and not args.ack_near_matches):
            check=base/("precheck_"+args.source_type+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            check.mkdir()
            write_rows(check/"manifest.csv",items)
            write_rows(check/"near_duplicate_candidates.csv",flags,fields)
            write_json(check/"precheck.json",dict(source_type=args.source_type,n=len(items),near_duplicate_flags=len(flags),original_lock_sha256=provenance["lock_sha256"],inference_performed=False))
            print(f"Precheck files: {check}")
            if flags:
                print("REVIEW REQUIRED. Inspect candidates before running. Do not use --ack-near-matches until reviewed.")
                return
            print("CHECK PASSED. No inference or training. Run again without --check.")
            return
        dataset_name="synthetic_robustness" if args.source_type=="synthetic" else "real_external_unverified_source"
        out=base/(dataset_name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"));out.mkdir()
        # Save the manifest before model inference, preventing outcome-dependent data selection.
        write_rows(out/"manifest.csv",items);write_rows(out/"near_duplicate_candidates.csv",flags,fields)
        config=dict(status="started",dataset_name=dataset_name,source_type=args.source_type,
                provenance_statement="User-confirmed AI-generated images; not independent real-world photographs." if args.source_type=="synthetic" else "User-described real images; source and independence must be documented separately.",
                model_scope="Original locked M0-M4 selected checkpoints; M5 referral policy. Not three-seed means. M6-M8 not evaluated.",
                original_comparison="Original saved selected-checkpoint test predictions, not re-run or test tuned.",
                external=str(external),n=len(items),group_counts={f"{c}/{l}":sum(r["category"]==c and r["condition"]==l for r in items) for c in CATEGORIES for l in CLASSES},
                exact_duplicate_check="original raw SHA and decoded prepared pixels; within-new-set same checks",
                near_duplicate_screen="64-bit dHash on prepared 224px images, Hamming <=4; heuristic only",
                near_duplicate_flags=len(flags),ack_near_matches=args.ack_near_matches,
                model_device=args.device,batch_size=args.batch_size,threads=args.threads,environment=environment,
                lock=provenance,bootstrap_note="2,000 stratified image resamples, conditional on the fixed sample/source and model checkpoints; not source-level uncertainty.",
                script_sha256=sha256_file(Path(__file__).resolve()))
        write_json(out/"evaluation_config.json",config)
        items=infer(items,images,specs,root,args.device,torch,np,fi,deploy,args.batch_size)
        write_rows(out/"external_predictions.csv",items)
        write_rows(out/"historical_test_predictions.csv",original)
        a,b,c=summarize(items,dataset_name,np);oa,ob,oc=summarize(original,"historical_reserved_test",np)
        write_rows(out/"binary_metrics.csv",a+oa);write_rows(out/"referral_metrics.csv",b+ob);write_rows(out/"confusion_matrices.csv",c+oc)
        print("Calculating conditional bootstrap confidence intervals...",flush=True)
        write_rows(out/"external_bootstrap_ci.csv",bootstrap_external(items,dataset_name,np))
        config["status"]="completed";write_json(out/"evaluation_config.json",config)
        zpath=out/"external_test_numeric_results.zip"
        with zipfile.ZipFile(zpath,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for f in out.iterdir():
                if f.is_file() and f.suffix in (".json",".csv"):z.write(f,f.name)
        print("\nMODEL COMPARISON (selected checkpoints, threshold 0.50):")
        for r in a:
            if r["category"]=="all" and r["protocol"]=="binary_0.50":
                print(f"  {r['model']} | accuracy {100*r['accuracy']:.2f}% | F1 {r['f1']:.4f} | AUROC {r['auroc']:.4f} | missed damage {r['fn']}")
        r=next(r for r in b if r["category"]=="all")
        acc="undefined" if r["accepted_accuracy"] is None else f"{100*r['accepted_accuracy']:.2f}%"
        print(f"M5 referral: coverage {100*r['coverage']:.2f}%, accepted accuracy {acc}, accepted missed damage {r['accepted_fn']}, referred {r['referred_n']}.")
        if args.source_type=="synthetic":print("NOTE: Synthetic robustness only. A separate real-photo source test is still required.")
        print(f"COMPLETE. Send this ZIP (no photos): {zpath}")
    finally:pre.close()


if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"EXTERNAL TEST STOPPED: {exc}",file=sys.stderr)
        print("Do not retrain, edit the locked models, or change thresholds. Send the error.",file=sys.stderr)
        sys.exit(1)
