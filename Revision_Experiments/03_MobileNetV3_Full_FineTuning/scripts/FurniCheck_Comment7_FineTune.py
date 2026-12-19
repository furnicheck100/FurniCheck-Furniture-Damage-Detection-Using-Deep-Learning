"""Comment 7 — controlled, fully fine-tuned MobileNetV3 experiments.

New experiment only. Original data, feature caches, checkpoints and result
files are read-only. Run --check, --train, then --evaluate only after all six
final models have been locked. Historical test exposure remains a limitation.

The full students use the original architecture, three matched ImageNet
initializations, fixed hyperparameters, original train/val split for early
stopping, and seed-specific epoch counts to refit on all development images.
KD teacher scores are re-fit out-of-fold on the applicable training set only.
No original test images or saved test probabilities are loaded by --train.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import random
import sys
import time
import zipfile
from collections import Counter

sys.dont_write_bytecode = True
SEEDS = (42, 43, 44)
METHODS = ("Full_noKD", "Full_KD")
EXPECTED_INFERENCE_SHA = "6958c6aeb3b3381ed4688c2bdb9a3dfe164198952440bd682716132032184716"
PROTOCOL = {
    "version": "comment7_full_finetune_v1",
    "seeds": list(SEEDS),
    "architecture": "original MobileNetV3-Large backbone + 960-to-1 linear head",
    "initialization": "torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V1, not original trained student",
    "trainable": "all parameters; backbone BatchNorm in training mode",
    "optimizer": "AdamW", "backbone_lr": 1e-4, "head_lr": 1e-3,
    "weight_decay": 1e-4, "batch_size": 16, "eval_batch_size": 32,
    "dropout": 0.0, "augmentation": "none; original prepared 224x224",
    "max_epochs": 25, "patience": 5, "early_stop_min_delta": 1e-5,
    "early_stop_metric": "validation hard-label BCE, minimize",
    "refit": "reinitialize each seed; fit on all 1,278 train+val images for its corresponding early-selected epoch count",
    "kd_temperature": 1.0, "kd_alpha_hard": 0.3,
    "teacher": "locked M1 (DINOv2-Base+CLIP+LR); re-fit on applicable training-only out-of-fold features; no validation/test labels",
    "threshold": 0.5, "bootstrap_replicates": 2000,
    "bootstrap": "paired stratified image bootstrap across six furniture-condition strata, mean metrics across fixed three seeds; conditional on trained seeds",
    "precision": "CUDA FP16 autocast with GradScaler for training, FP32 evaluation, TF32 disabled",
    "selection_scope": "original train (1050), validation (228); no test inputs or predictions until final checkpoint lock",
    "historical_test_note": "Original reserved test (222) has prior exposure; these are exploratory follow-up results, not pristine confirmation.",
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(b)
    return digest.hexdigest()


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(path, payload, torch):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def write_csv(path, rows):
    need(bool(rows), f"Empty result: {path}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class Prepared:
    def __init__(self, source):
        self.source = Path(source).resolve()
        self.z = None
        if self.source.is_dir():
            found = ([self.source/"metadata.csv"] if (self.source/"metadata.csv").is_file()
                     else sorted(self.source.rglob("metadata.csv")))
            need(len(found) == 1, f"Expected exactly one metadata.csv; found {len(found)}")
            self.base = found[0].parent
        elif self.source.is_file() and zipfile.is_zipfile(self.source):
            self.z = zipfile.ZipFile(self.source)
            self.members = {p.replace("\\","/"):p for p in self.z.namelist()}
            found = [p for p in self.members if PurePosixPath(p).name == "metadata.csv" and "__MACOSX" not in p]
            need(len(found)==1, f"Expected one metadata.csv inside ZIP; found {len(found)}")
            self.base = PurePosixPath(found[0]).parent
        else:
            raise FileNotFoundError(f"Preprocessed directory or ZIP not found: {source}")

    def read(self, path):
        rel=PurePosixPath(str(path).replace("\\","/"))
        need(not rel.is_absolute() and ".." not in rel.parts, f"Unsafe preprocessing path: {rel}")
        if self.z:
            return self.z.read(self.members[str(self.base/rel)])
        return (self.base/str(rel)).read_bytes()

    def close(self):
        if self.z:
            self.z.close()


def setup():
    # Keep the CPU OOF logistic fits reproducible across fresh processes.
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]="1"
    import importlib.util
    missing=[m for m in ("torch","torchvision","numpy","PIL","sklearn","joblib","threadpoolctl")
             if importlib.util.find_spec(m) is None]
    need(not missing, "Missing Python packages: "+", ".join(missing)+". Use the benchmark environment.")
    import torch
    import torchvision
    import numpy as np
    import sklearn
    from PIL import __version__ as pillow
    need(torch.cuda.is_available(), "CUDA GPU unavailable. Use the PyTorch CUDA environment; don't train on CPU.")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    print("GPU:",torch.cuda.get_device_name(0),"| CUDA",torch.version.cuda,flush=True)
    env={"python":platform.python_version(),"torch":str(torch.__version__),
         "torchvision":torchvision.__version__,"numpy":np.__version__,
         "sklearn":sklearn.__version__,"pillow":pillow,"cuda":torch.version.cuda,
         "cudnn":torch.backends.cudnn.version(),"gpu":torch.cuda.get_device_name(0),
         "gpu_vram_bytes":torch.cuda.get_device_properties(0).total_memory,
         "system":platform.platform()}
    return torch,torchvision,np,env


def verify_original(root):
    lock=read_json(root/"configs"/"locked_config.json")
    need(digest_json({k:v for k,v in lock.items() if k!="lock_sha256"})==lock["lock_sha256"],
         "Original locked configuration hash mismatch.")
    art={k.replace("\\","/"):v for k,v in lock["artifact_sha256"].items()}
    for rel in ("models/M1_lr.joblib",f"models/students/{lock['distillation']['m3_tag']}.pt",
                f"models/students/{lock['distillation']['m4_tag']}.pt"):
        need(sha(root/rel)==art[rel],f"Original artifact hash mismatch: {rel}")
    spec=lock["teacher"]
    need(spec["model_id"]=="M1" and spec["kind"]=="lr" and bool(spec["use_clip"]),
         "Unexpected original teacher; expected locked M1 logistic regression.")
    need(float(lock["distillation"]["T"])==1.0 and float(lock["distillation"]["alpha"])==0.3,
         "Unexpected original KD settings.")
    inference=root/"inference"/"furniture_inference.py"
    need(sha(inference)==EXPECTED_INFERENCE_SHA,"Original model source differs from previously verified file.")
    cfg=read_json(root/"configs"/"training_config.json")
    return lock,cfg,spec


def verify_metadata(pre,np):
    metadata_bytes=pre.read("metadata.csv")
    metadata=sorted(csv_rows(metadata_bytes),key=lambda r:r["image_id"])
    ids=[r["image_id"] for r in metadata]
    need(len(ids)==len(set(ids))==1500,"Expected original 1,500 unique image IDs.")
    need(Counter(r["split"] for r in metadata)=={"train":1050,"val":228,"test":222},"Unexpected split counts.")
    need(Counter(int(r["label"]) for r in metadata)=={0:749,1:751},"Unexpected class counts.")
    assignments={r["image_id"]:r for r in csv_rows(pre.read("split_assignments.csv"))}
    need(set(assignments)==set(ids),"Split assignments and metadata disagree.")
    by_group={}
    for r in metadata:
        a=assignments[r["image_id"]]
        need(all(str(a[k])==str(r[k]) for k in ("split","group_id","sha256","dev_fold")),
             f"Split metadata mismatch: {r['image_id']}")
        need(r["category"] in ("chair","sofa","table") and
             r["condition"]==("damaged" if int(r["label"]) else "good"),"Invalid category/condition")
        need(by_group.setdefault(r["group_id"],r["split"])==r["split"],"Group overlap across splits.")
        need(int(r["dev_fold"]) in range(5) if r["split"]!="test" else int(r["dev_fold"])==-1,
             "Invalid development fold assignment.")
    splits={s:np.array([i for i,r in enumerate(metadata) if r["split"]==s],dtype=int)
            for s in ("train","val","test")}
    splits["dev"]=np.sort(np.concatenate([splits["train"],splits["val"]]))
    y=np.array([int(r["label"]) for r in metadata],dtype=int)
    fold=np.array([int(r["dev_fold"]) for r in metadata],dtype=int)
    id_sha=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    return metadata,ids,splits,y,fold,{"metadata_sha256":hashlib.sha256(metadata_bytes).hexdigest(),
              "preprocessing_config_sha256":hashlib.sha256(pre.read("preprocessing_config.json")).hexdigest(),
              "image_ids_sha256":id_sha}


def load_teacher_features(root,ids,splits,meta_hash,spec,cfg,np):
    """Only cached development features, never test-scoped caches or test photos."""
    source_hash={}
    blocks=[]
    for model,res,keys,ckpt in (
        ("dino",int(spec["res"]),["cls","mean"] if spec["rep"]=="both" else [spec["rep"]],cfg["dino_ckpt"]),
        ("clip",int(cfg["clip_res"]),["emb"],cfg["clip_ckpt"])):
        stem=root/"features"/f"{model}_{res}_orig_dev"
        jp=stem.with_suffix(".json"); nz=stem.with_suffix(".npz")
        info=read_json(jp)
        expected={"scope":"dev","model":model,"resolution":res,"view":"orig","checkpoint":ckpt,
                  "image_ids_sha":meta_hash["image_ids_sha256"],"preprocessing_config_sha":meta_hash["preprocessing_config_sha256"],
                  "n_images":len(ids)}
        need(all(info.get(k)==v for k,v in expected.items()),f"Original feature cache provenance mismatch: {stem.name}")
        need(str(info.get("run","")).startswith(root.name),f"Feature cache run fingerprint mismatch: {stem.name}")
        with np.load(nz,allow_pickle=False) as f:
            need(list(f["image_ids"].astype(str))==ids,f"Feature image order mismatch: {stem.name}")
            for k in keys:
                a=f[k]
                need(a.ndim==2 and len(a)==len(ids),f"Feature dimensions mismatch: {stem.name}:{k}")
                need(np.isfinite(a[splits["dev"]]).all(),f"Nonfinite development features: {stem.name}:{k}")
                need(np.isnan(a[splits["test"]]).all(),f"Development cache unexpectedly includes test features: {stem.name}")
                blocks.append(a.astype(np.float32,copy=False))
        source_hash[jp.name]=sha(jp);source_hash[nz.name]=sha(nz)
    x=np.concatenate(blocks,axis=1)
    print("Verified original development-only feature caches:",x.shape,flush=True)
    return x,source_hash


def make_oof(x,y,fold,indices,spec,original_cfg,metadata,np):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from threadpoolctl import threadpool_limits
    targets=np.full(len(y),np.nan,np.float64)
    assignments=[]
    cw=spec["class_weight"]
    if cw in ("none","None"):cw=None
    for f in sorted(set(fold[indices])):
        tr=indices[fold[indices]!=f];ho=indices[fold[indices]==f]
        need(len(tr)>0 and len(ho)>0,"Empty OOF teacher fold.")
        need(not set(tr)&set(ho),"OOF teacher leakage.")
        need(not {metadata[i]["group_id"] for i in tr}&{metadata[i]["group_id"] for i in ho},
             "OOF teacher group leakage.")
        pipe=make_pipeline(StandardScaler(),LogisticRegression(C=float(spec["C"]),class_weight=cw,
                            max_iter=int(original_cfg["lr_max_iter"]),solver="lbfgs",tol=1e-4))
        with threadpool_limits(limits=1):
            pipe.fit(x[tr],y[tr])
            targets[ho]=pipe.decision_function(x[ho])
        assignments.append({"fold":int(f),"fit_n":len(tr),"held_out_n":len(ho),
                            "fit_id_sha256":hashlib.sha256("\n".join(metadata[i]["image_id"] for i in tr).encode()).hexdigest(),
                            "heldout_id_sha256":hashlib.sha256("\n".join(metadata[i]["image_id"] for i in ho).encode()).hexdigest()})
    need(np.isfinite(targets[indices]).all() and np.isnan(np.delete(targets,indices)).all(),
         "Teacher targets must exist only for the applicable train indices.")
    return targets,assignments


def read_image(pre,row,torch,np):
    from PIL import Image
    blob=pre.read(row["path_224"])
    with Image.open(io.BytesIO(blob)) as im:
        need(im.size==(224,224) and im.mode=="RGB",f"Expected original prepared RGB 224 photo: {row['image_id']}")
        arr=np.asarray(im).copy()
    x0,y0,x1,y1=[int(row[f"content_{k}_224"]) for k in ("x0","y0","x1","y1")]
    need(0<=x0<x1<=224 and 0<=y0<y1<=224,"Invalid content box.")
    mask=np.ones((224,224),dtype=bool);mask[y0:y1,x0:x1]=False
    need(abs(float(mask.mean())-float(row["pad_fraction_224"]))<1e-6,"Padding fraction mismatch.")
    need(not mask.any() or bool((arr[mask]==[127,127,127]).all()),"Original padding pixels mismatch.")
    return torch.from_numpy(arr).permute(2,0,1),hashlib.sha256(blob).hexdigest()


def load_images(pre,metadata,indices,torch,np):
    # Dense tensor indexed by local positions, not by original indices.
    imgs=[]; hashes=[]
    for j,i in enumerate(indices,1):
        t,h=read_image(pre,metadata[i],torch,np);imgs.append(t);hashes.append(h)
        if j%300==0 or j==len(indices):print(f"Loaded {j}/{len(indices)} authorized split images",flush=True)
    return torch.stack(imgs).to("cuda"),hashes


def seed_all(seed,torch,np):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def state_hash(state):
    h=hashlib.sha256()
    for k in sorted(state):
        a=state[k].detach().cpu().contiguous().numpy()
        h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def initial_model(fi,seed,torch,np):
    seed_all(seed,torch,np)
    net=fi.Student(pretrained=True)
    net.head[0].p=PROTOCOL["dropout"]
    for p in net.parameters():p.requires_grad_(True)
    need(sum(p.numel() for p in net.parameters())==2_972_913,"Unexpected model architecture/parameter count.")
    return net


def sigmoid(z,np):
    return 1/(1+np.exp(-np.clip(np.asarray(z,dtype=np.float64),-60,60)))


def metrics(y,z,np):
    from sklearn.metrics import roc_auc_score,average_precision_score
    p=sigmoid(z,np);pred=p>=PROTOCOL["threshold"]
    tp=int(np.sum(pred&(y==1)));tn=int(np.sum(~pred&(y==0)))
    fp=int(np.sum(pred&(y==0)));fn=int(np.sum(~pred&(y==1)))
    return {"accuracy":float((pred==y).mean()),"f1":2*tp/max(1,2*tp+fp+fn),
            "auroc":float(roc_auc_score(y,z)),"ap":float(average_precision_score(y,z)),
            "recall":tp/max(1,tp+fn),"specificity":tn/max(1,tn+fp),
            "precision":tp/max(1,tp+fp),"tp":tp,"tn":tn,"fp":fp,"fn":fn}


def eval_logits(net,images,indices,torch):
    net.eval()
    zs=[]
    with torch.no_grad():
        for i in range(0,len(indices),PROTOCOL["eval_batch_size"]):
            b=torch.as_tensor(indices[i:i+PROTOCOL["eval_batch_size"]],device="cuda")
            z=net(images[b].float()/255.).float()
            zs.append(z.cpu())
    return torch.cat(zs).numpy()


def train_one(out,fi,method,seed,stage,images,global_indices,fit, holdout,y,teacher,
              target_epochs,protocol_hash,torch,np):
    import torch.nn.functional as F
    name=f"{stage}_{method}_seed{seed}"
    ck=out/"models"/f"{name}.pt";resume=out/"models"/f"{name}.resume.pt"
    loc={int(g):i for i,g in enumerate(global_indices)}
    tr=np.array([loc[int(i)] for i in fit],dtype=int)
    ho=np.array([loc[int(i)] for i in holdout],dtype=int)
    local_y=y[global_indices]
    seed_all(seed,torch,np)
    net=initial_model(fi,seed,torch,np)
    initial={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    initial_sha=state_hash(initial)
    signature=digest_json({"protocol":protocol_hash,"stage":stage,"method":method,"seed":seed,
                          "fit":fit.tolist(),"holdout":holdout.tolist(),"target_epochs":target_epochs,
                          "initial_state_sha256":initial_sha,
                          "teacher_targets_sha256":hashlib.sha256(teacher[fit].tobytes()).hexdigest() if method=="Full_KD" else None})
    if ck.exists():
        saved=torch.load(ck,map_location="cpu",weights_only=False)
        need(saved["signature"]==signature,"Existing checkpoint conflicts with locked protocol.")
        print(f"Reusing completed {name}",flush=True)
        return ck,saved
    net=net.to("cuda")
    params=sum(p.numel() for p in net.parameters())
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    need(params==trainable==2_972_913,"Expected every parameter to be trainable.")
    opt=torch.optim.AdamW([{"params":net.features.parameters(),"lr":PROTOCOL["backbone_lr"]},
                           {"params":net.head.parameters(),"lr":PROTOCOL["head_lr"]}],
                           weight_decay=PROTOCOL["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    yy=torch.as_tensor(local_y,dtype=torch.float32,device="cuda")
    tt=torch.as_tensor(teacher[global_indices],dtype=torch.float32,device="cuda") if method=="Full_KD" else None
    n_epochs=target_epochs or PROTOCOL["max_epochs"]
    start=1;best_loss=float("inf");best_epoch=0;best_state=None;bad=0;history=[]
    g=torch.Generator().manual_seed(seed)
    if resume.exists():
        r=torch.load(resume,map_location="cpu",weights_only=False)
        need(r["signature"]==signature,"Resume checkpoint conflicts with locked protocol.")
        net.load_state_dict(r["net"]);opt.load_state_dict(r["optimizer"]);scaler.load_state_dict(r["scaler"])
        start=r["epoch"]+1;best_loss=r["best_loss"];best_epoch=r["best_epoch"]
        best_state=r["best_state"];bad=r["bad"];history=r["history"];g.set_state(r["generator"])
        torch.set_rng_state(r["torch_rng"]);torch.cuda.set_rng_state_all(r["cuda_rng"])
        del r
        print(f"Resuming {name} at epoch {start}",flush=True)
    if not target_epochs and bad>=PROTOCOL["patience"]:start=n_epochs+1
    print(f"Training {name}; {len(tr)} training images, {len(ho)} validation, all {trainable:,} parameters",flush=True)
    for epoch in range(start,n_epochs+1):
        tick=time.perf_counter();net.train()
        need(net.features.training,"Backbone must be in training mode.")
        perm=tr[torch.randperm(len(tr),generator=g).numpy()]
        if len(perm)%PROTOCOL["batch_size"]==1:perm=np.concatenate([perm,perm[:1]])
        loss_sum=0.;seen=0
        for j in range(0,len(perm),PROTOCOL["batch_size"]):
            b=torch.as_tensor(perm[j:j+PROTOCOL["batch_size"]],device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                s=net(images[b].float()/255.)
            s=s.float()
            hard=F.binary_cross_entropy_with_logits(s,yy[b])
            if method=="Full_KD":
                T=PROTOCOL["kd_temperature"];alpha=PROTOCOL["kd_alpha_hard"]
                pt=torch.sigmoid(tt[b]/T)
                soft=(F.binary_cross_entropy_with_logits(s/T,pt,reduction="none")-
                      F.binary_cross_entropy(pt,pt,reduction="none")).mean()
                loss=alpha*hard+(1-alpha)*T*T*soft
            else:loss=hard
            need(bool(torch.isfinite(loss).item()),"Non-finite loss. Stop; do not tune against the test set.")
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            loss_sum+=float(loss.detach())*len(b);seen+=len(b)
        rec={"epoch":epoch,"objective":loss_sum/seen,"seconds":time.perf_counter()-tick}
        if target_epochs:
            best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            z=eval_logits(net,images,ho,torch)
            vl=float(np.mean(np.logaddexp(0,z.astype(np.float64))-local_y[ho]*z))
            m=metrics(local_y[ho],z,np)
            rec.update(val_bce=vl,val_auroc=m["auroc"],val_accuracy=m["accuracy"],val_f1=m["f1"])
            if vl<best_loss-PROTOCOL["early_stop_min_delta"]:
                best_loss=vl;best_epoch=epoch;bad=0
                best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            else:bad+=1
        history.append(rec)
        atomic_torch_save(resume,{"signature":signature,"epoch":epoch,"net":net.state_dict(),
                                 "optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"best_loss":best_loss,
                                 "best_epoch":best_epoch,"best_state":best_state,"bad":bad,"history":history,
                                 "generator":g.get_state(),"torch_rng":torch.get_rng_state(),
                                 "cuda_rng":torch.cuda.get_rng_state_all()},torch)
        print(f"  epoch {epoch:02d}/{n_epochs} | loss={rec['objective']:.4f}"+
             (f" | val BCE={rec['val_bce']:.4f} | val AUROC={rec['val_auroc']:.4f} | best={best_epoch}" if not target_epochs else ""),
             f"| {rec['seconds']:.1f}s",flush=True)
        if not target_epochs and bad>=PROTOCOL["patience"]:break
    need(best_state is not None and best_epoch>0,"No trained checkpoint selected.")
    keys={k for k,_ in net.named_parameters()}
    changed=[k for k in keys if not torch.equal(initial[k],best_state[k])]
    n_backbone=sum(k.startswith("features.") for k in changed)
    need(n_backbone>0,"No backbone parameter tensors changed.")
    payload={"signature":signature,"method":method,"stage":stage,"seed":seed,"best_epoch":best_epoch,
             "state_dict":best_state,"initial_state_sha256":initial_sha,"trained_state_sha256":state_hash(best_state),
             "total_params":params,"trainable_params":trainable,"changed_backbone_parameter_tensors":n_backbone,
             "backbone_parameter_tensors":sum(k.startswith("features.") for k in keys),
             "state_tensor_bytes":sum(v.numel()*v.element_size() for v in best_state.values()),"history":history}
    atomic_torch_save(ck,payload,torch)
    write_csv(out/"histories"/f"{name}.csv",history)
    resume.unlink(missing_ok=True)
    del net,opt,scaler,yy,tt
    torch.cuda.empty_cache()
    return ck,payload


def seed_metrics(y,logits,np):
    return [metrics(y,z,np) for z in logits]


def summarize(split,y,logits,np):
    out=[]
    for method,zs in logits.items():
        ms=seed_metrics(y,zs,np)
        for k in ("accuracy","f1","auroc","ap","recall","specificity","precision"):
            v=[m[k] for m in ms]
            out.append({"split":split,"model":method,"metric":k,"mean":float(np.mean(v)),
                        "sample_sd":float(np.std(v,ddof=1)),"n_seeds":len(v)})
    return out


def paired_boot(split,y,strata,logits,np):
    # Paired across images and identical seeds. Intervals are conditional on these three fits.
    from sklearn.metrics import roc_auc_score
    rng=np.random.default_rng(42)
    groups=[np.flatnonzero(strata==s) for s in sorted(set(strata))]
    need(all(len(g)>0 for g in groups),"Empty bootstrap stratum.")
    reps=PROTOCOL["bootstrap_replicates"]
    names=list(logits)
    vals={k:np.empty((reps,3),dtype=np.float64) for k in names}
    for j in range(reps):
        ind=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        yt=y[ind]
        for name,zs in logits.items():
            a=zs[:,ind]
            pred=a>=0 # threshold .5
            acc=(pred==yt[None,:]).mean(axis=1).mean()
            tp=np.sum(pred&(yt[None,:]==1),axis=1)
            fp=np.sum(pred&(yt[None,:]==0),axis=1)
            fn=np.sum(~pred&(yt[None,:]==1),axis=1)
            f1=np.mean(2*tp/np.maximum(1,2*tp+fp+fn))
            auc=np.mean([roc_auc_score(yt,z) for z in a])
            vals[name][j]=[acc,f1,auc]
    summary=[];deltas=[]
    for name in names:
        point=seed_metrics(y,logits[name],np)
        for k,metric in enumerate(("accuracy","f1","auroc")):
            lo,hi=np.quantile(vals[name][:,k],[.025,.975])
            summary.append({"split":split,"model":name,"metric":metric,
                            "mean":float(np.mean([p[metric] for p in point])),"ci95_low":float(lo),"ci95_high":float(hi)})
    pairs=[("Full_KD","Full_noKD")]
    if "Frozen_KD" in names:pairs += [("Full_KD","Frozen_KD"),("Full_noKD","Frozen_noKD")]
    for a,b in pairs:
        ma=seed_metrics(y,logits[a],np);mb=seed_metrics(y,logits[b],np)
        for k,metric in enumerate(("accuracy","f1","auroc")):
            lo,hi=np.quantile(vals[a][:,k]-vals[b][:,k],[.025,.975])
            deltas.append({"split":split,"comparison":f"{a} - {b}","metric":metric,
                           "delta":float(np.mean([p[metric] for p in ma])-np.mean([p[metric] for p in mb])),
                           "ci95_low":float(lo),"ci95_high":float(hi)})
    return summary,deltas


def evaluate_states(fi,states,images,indices,y,torch,np):
    out={}
    for method,paths in states.items():
        zz=[]
        for path in paths:
            saved=torch.load(path,map_location="cpu",weights_only=False)
            net=fi.Student(pretrained=False).to("cuda");net.head[0].p=0.
            net.load_state_dict(saved["state_dict"])
            zz.append(eval_logits(net,images,indices,torch))
            del net;torch.cuda.empty_cache()
        out[method]=np.stack(zz)
    return out


def save_split_results(out,split,metadata,indices,y,zs,np):
    ys=y[indices];strata=np.array([metadata[i]["category"]+"_"+metadata[i]["condition"] for i in indices])
    rows=[]
    for method,arr in zs.items():
        for seed,m in zip(SEEDS,seed_metrics(ys,arr,np)):
            rows.append({"split":split,"model":method,"seed":seed,**m})
    write_csv(out/f"{split}_seed_metrics.csv",rows)
    write_csv(out/f"{split}_mean_sd.csv",summarize(split,ys,zs,np))
    pred=[]
    for j,i in enumerate(indices):
        r={"image_id":metadata[i]["image_id"],"category":metadata[i]["category"],"label":int(ys[j])}
        for method,arr in zs.items():
            for k,seed in enumerate(SEEDS):r[f"{method}_seed{seed}_logit"]=float(arr[k,j])
        pred.append(r)
    write_csv(out/f"{split}_predictions.csv",pred)
    ci,delta=paired_boot(split,ys,strata,zs,np)
    write_csv(out/f"{split}_bootstrap_ci.csv",ci);write_csv(out/f"{split}_paired_deltas.csv",delta)
    print(f"{split} mean +/- sample SD and paired bootstrap intervals saved.",flush=True)


def save_zip(out,stage):
    allowed=[p for p in out.glob("*.json")]+[p for p in out.glob("*.csv")]
    allowed+=list((out/"histories").glob("*.csv"))
    path=out/f"comment7_{stage}_results.zip"
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(allowed):z.write(p,arcname=p.relative_to(out).as_posix())
    return path


def run(args):
    root=Path(args.root).resolve();out=Path(args.output).resolve()
    need(out!=root and root not in out.parents,"Output must be outside the original run directory.")
    pre=Prepared(args.preprocessed)
    try:
        need(not pre.source.is_dir() or (out!=pre.source and pre.source not in out.parents),"Output must be outside the preprocessing directory.")
        torch,tv,np,env=setup()
        lock,cfg,spec=verify_original(root)
        meta,ids,splits,y,fold,meta_hash=verify_metadata(pre,np)
        x,feature_hashes=load_teacher_features(root,ids,splits,meta_hash,spec,cfg,np)
        sys.path.insert(0,str(root/"inference"))
        import furniture_inference as fi
        need(Path(fi.__file__).resolve()==(root/"inference"/"furniture_inference.py").resolve(),"Wrong inference module imported.")
        # Pretrained weights may be fetched into the ordinary Torch cache if absent.
        net=initial_model(fi,42,torch,np)
        sample_hash=state_hash(net.state_dict())
        del net
        url=tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1.url
        weight_path=Path(torch.hub.get_dir())/"checkpoints"/url.rsplit("/",1)[-1]
        need(weight_path.is_file(),"Cannot identify original ImageNet pretrained weights cache.")
        teacher_train,folds_train=make_oof(x,y,fold,splits["train"],spec,cfg,meta,np)
        teacher_dev,folds_dev=make_oof(x,y,fold,splits["dev"],spec,cfg,meta,np)
        # Test labels are never used by the OOF fitting; the only valid target positions
        # correspond to the authorized fit set. Check this independently.
        need(np.isnan(teacher_train[splits["val"]]).all() and np.isnan(teacher_train[splits["test"]]).all()
             and np.isnan(teacher_dev[splits["test"]]).all(),"Teacher target leakage.")
        protocol={**PROTOCOL,"script_sha256":sha(Path(__file__).resolve()),"original_run":str(root),
                  "original_lock_sha256":lock["lock_sha256"],"original_inference_sha256":EXPECTED_INFERENCE_SHA,
                  "dataset":meta_hash,"feature_cache_sha256":feature_hashes,
                  "imagenet_weights_url":url,"imagenet_weights_sha256":sha(weight_path),
                  "seed42_initial_state_sha256":sample_hash,"teacher_locked_specification":spec,
                  "teacher_oof_train_sha256":hashlib.sha256(teacher_train[splits["train"]].tobytes()).hexdigest(),
                  "teacher_oof_dev_sha256":hashlib.sha256(teacher_dev[splits["dev"]].tobytes()).hexdigest(),
                  "teacher_train_folds":folds_train,"teacher_dev_folds":folds_dev,"environment":env}
        protocol_hash=digest_json(protocol)
        print("Original checkpoint, split, feature caches, GPU, pretrained weights, and training-only teacher targets verified.",flush=True)
        print("Protocol SHA-256:",protocol_hash,flush=True)
        if args.check:
            read_image(pre,meta[int(splits["train"][0])],torch,np)
            print("CHECK PASSED. No training and no test image access.",flush=True);return
        out.mkdir(parents=True,exist_ok=True);(out/"models").mkdir(exist_ok=True);(out/"histories").mkdir(exist_ok=True)
        pp=out/"training_protocol.json"
        if pp.exists():need(read_json(pp)=={"protocol":protocol,"protocol_sha256":protocol_hash},"Existing experiment protocol differs. Do not overwrite; use a new output directory only for a justified new experiment.")
        else:
            need(args.train,"Run --train before --evaluate.")
            atomic_json(pp,{"protocol":protocol,"protocol_sha256":protocol_hash})
        final_lock=out/"final_checkpoint_lock.json"
        if args.train:
            if final_lock.exists():
                # If interrupted during validation-report generation, recover without retraining.
                fl=read_json(final_lock)
                need(fl["protocol_sha256"]==protocol_hash,"Final checkpoint lock and protocol do not match.")
                for r in fl["final_models"]+fl["early_models"]:
                    need(sha(out/r["file"])==r["sha256"],f"Locked checkpoint changed: {r['file']}")
                if not (out/"comment7_training_results.zip").exists():
                    dev=splits["dev"]
                    images,_=load_images(pre,meta,dev,torch,np)
                    val_paths={m:[out/next(r["file"] for r in fl["early_models"] if r["model"]==m and r["seed"]==seed)
                                  for seed in SEEDS] for m in METHODS}
                    pos=np.array([int(np.where(dev==i)[0][0]) for i in splits["val"]])
                    zs=evaluate_states(fi,val_paths,images,pos,y,torch,np)
                    save_split_results(out,"validation",meta,splits["val"],y,zs,np)
                    report=save_zip(out,"training")
                    print("Recovered validation results ZIP:",report,flush=True)
                print("All final checkpoints already locked. Use --evaluate after reviewing development results.",flush=True)
                return
            dev=splits["dev"]
            images,img_hashes=load_images(pre,meta,dev,torch,np)
            atomic_json(out/"dev_image_hashes.json",{"images":[{"image_id":ids[i],"sha256":h} for i,h in zip(dev,img_hashes)]})
            # The only teacher targets stored are for train or development fits.
            rows=[{"image_id":ids[i],"split":meta[i]["split"],"dev_fold":int(fold[i]),
                   "train_oof_logit":float(teacher_train[i]) if np.isfinite(teacher_train[i]) else "",
                   "dev_oof_logit":float(teacher_dev[i])} for i in dev]
            write_csv(out/"teacher_oof_targets.csv",rows)
            val_paths={m:[] for m in METHODS};final_paths={m:[] for m in METHODS}
            val_results=[];final_entries=[]
            for seed in SEEDS:
                for method in METHODS:
                    ck,payload=train_one(out,fi,method,seed,"early",images,dev,splits["train"],splits["val"],y,
                                         teacher_train,None,protocol_hash,torch,np)
                    val_paths[method].append(ck)
                    val_results.append({"model":method,"seed":seed,"selected_epoch":payload["best_epoch"],
                                        "initial_state_sha256":payload["initial_state_sha256"],
                                        "changed_backbone_parameter_tensors":payload["changed_backbone_parameter_tensors"],
                                        "backbone_parameter_tensors":payload["backbone_parameter_tensors"]})
                    # Fresh ImageNet initialization, refit on all development data.
                    final,fp=train_one(out,fi,method,seed,"final",images,dev,dev,np.array([],dtype=int),y,
                                        teacher_dev,payload["best_epoch"],protocol_hash,torch,np)
                    need(fp["initial_state_sha256"]==payload["initial_state_sha256"],"Refit initialization mismatch.")
                    final_paths[method].append(final)
                    final_entries.append({"model":method,"seed":seed,"epochs":fp["best_epoch"],"file":final.relative_to(out).as_posix(),
                                          "sha256":sha(final),"total_params":fp["total_params"],"trainable_params":fp["trainable_params"],
                                          "initial_state_sha256":fp["initial_state_sha256"],"trained_state_sha256":fp["trained_state_sha256"],
                                          "changed_backbone_parameter_tensors":fp["changed_backbone_parameter_tensors"],
                                          "backbone_parameter_tensors":fp["backbone_parameter_tensors"],
                                          "state_tensor_bytes":fp["state_tensor_bytes"]})
            for seed in SEEDS:
                pair=[r for r in final_entries if r["seed"]==seed]
                need(len(pair)==2 and pair[0]["initial_state_sha256"]==pair[1]["initial_state_sha256"],
                     "Matched students do not have identical initialization.")
            write_csv(out/"early_epoch_selection.csv",val_results)
            write_csv(out/"final_models.csv",final_entries)
            # Lock weights before any test is evaluated. Validation CI may be recomputed
            # only from the same locked early checkpoints.
            atomic_json(final_lock,{"protocol_sha256":protocol_hash,"final_models":final_entries,
                                    "early_models":[{"model":m,"seed":s,"file":v.relative_to(out).as_posix(),"sha256":sha(v)}
                                                    for m in METHODS for s,v in zip(SEEDS,val_paths[m])],
                                    "test_not_evaluated_when_locked":True})
            pos=np.array([int(np.where(dev==i)[0][0]) for i in splits["val"]])
            zs=evaluate_states(fi,val_paths,images,pos,y,torch,np)
            save_split_results(out,"validation",meta,splits["val"],y,zs,np)
            report=save_zip(out,"training")
            print("\nTRAINING COMPLETE — six final full-fine-tuned models locked. Test images not loaded.")
            print("Training results ZIP:",report)
            print("Review validation results before running --evaluate. Do not tune on the historical test set.")
            return
        # Separate, explicit test evaluation phase.
        need(final_lock.is_file(),"No final checkpoint lock. Complete --train first.")
        fl=read_json(final_lock)
        need(fl["protocol_sha256"]==protocol_hash,"Final checkpoint lock and protocol do not match.")
        states={m:[] for m in METHODS}
        for method in METHODS:
            for seed in SEEDS:
                r=next(i for i in fl["final_models"] if i["model"]==method and i["seed"]==seed)
                p=out/r["file"]
                need(sha(p)==r["sha256"],f"Locked model changed: {p.name}")
                states[method].append(p)
        if (out/"comment7_test_results.zip").exists():
            print("Test evaluation already completed:",out/"comment7_test_results.zip");return
        need((out/"validation_mean_sd.csv").exists(),"Training validation report missing; complete training first.")
        test=splits["test"]
        images,hashes=load_images(pre,meta,test,torch,np)
        zs=evaluate_states(fi,states,images,np.arange(len(test)),y,torch,np)
        # Original frozen three-seed predictions, exact original test-aligned arrays.
        original_pred=csv_rows((root/"predictions"/"test_predictions.csv").read_bytes())
        need([r["image_id"] for r in original_pred]==[ids[i] for i in test],"Historical test predictions not aligned.")
        with np.load(root/"predictions"/"test_seed_logits.npz",allow_pickle=False) as f:
            for key,name in (("M3","Frozen_noKD"),("M4","Frozen_KD")):
                arr=f[key]
                need(arr.shape==(3,len(test)) and np.isfinite(arr).all(),f"Historical {key} logits malformed.")
                need(np.allclose(arr[0],[float(r[f"logit_{key}"]) for r in original_pred],rtol=1e-5,atol=1e-5),
                     f"Historical seed-42 {key} logits do not match saved test predictions.")
                zs[name]=arr.astype(np.float64)
        atomic_json(out/"test_image_hashes.json",{"images":[{"image_id":ids[i],"sha256":h} for i,h in zip(test,hashes)]})
        save_split_results(out,"test",meta,test,y,zs,np)
        atomic_json(out/"test_evaluation_record.json",{"final_lock_sha256":sha(final_lock),"test_count":len(test),
                     "historical_test_predictions_sha256":sha(root/"predictions"/"test_predictions.csv"),
                     "historical_seed_logits_sha256":sha(root/"predictions"/"test_seed_logits.npz"),
                     "note":PROTOCOL["historical_test_note"]})
        report=save_zip(out,"test")
        print("\nTEST EVALUATION COMPLETE. Results ZIP:",report,flush=True)
    finally:
        pre.close()


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root",required=True)
    p.add_argument("--preprocessed",required=True)
    p.add_argument("--output",required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true")
    g.add_argument("--train",action="store_true")
    g.add_argument("--evaluate",action="store_true")
    args=p.parse_args()
    try:run(args)
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume from the most recent completed epoch.",file=sys.stderr);return 130
    except Exception as e:
        print(f"COMMENT 7 STOPPED: {e}",file=sys.stderr)
        print("Send the message and do not change the original models or test settings.",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":sys.exit(main())
