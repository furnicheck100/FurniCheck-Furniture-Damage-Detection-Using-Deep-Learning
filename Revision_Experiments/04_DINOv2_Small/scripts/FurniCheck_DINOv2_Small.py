"""FurniCheck Comment 7 — DINOv2-Small frozen-feature baseline.
Stages: --check; --train (development only); --evaluate (locked historical test);
--benchmark (independent CPU sessions for Base, Small, and fully tuned students).
Original training folders and preprocessing are read-only. Network access may
be needed once to load the official facebook/dinov2-small pretrained weights.
"""
import argparse,csv,hashlib,io,json,math,os,platform,random,subprocess,sys,time,zipfile,gc
from datetime import datetime
from pathlib import Path,PurePosixPath
from collections import Counter
sys.dont_write_bytecode=True
EXPECTED_INFERENCE_SHA="6958c6aeb3b3381ed4688c2bdb9a3dfe164198952440bd682716132032184716"
CHECKPOINT="facebook/dinov2-small"
PROTOCOL={"version":"comment7_dinov2_small_v1","checkpoint":CHECKPOINT,"frozen_encoder":True,
 "resolutions":[224,448],"representations":["cls","mean","both"],
 "C_grid":[1e-5,1e-4,1e-3,1e-2,1e-1,1.0,10.0],"class_weights":[None,"balanced"],
 "selection":"Maximum mean AUROC across the original five development folds. Candidates within 0.0001 of best: smaller resolution, single-token representation first (cls before mean), smaller C, unweighted first.",
 "solver":"lbfgs","max_iter":5000,"tol":1e-4,"feature_scaler":"StandardScaler, fit on each training fold only",
 "threshold":0.5,"bootstrap_replicates":2000,"bootstrap_seed":42,
 "bootstrap":"Stratified paired image bootstrap by category and condition, conditional on selected fitted models",
 "refit":"Single deterministic LR fit on all 1278 development images",
 "test_scope":"Historical reserved test 222 images; prior exposure means exploratory follow-up, not independent confirmation.",
 "precision":"FP32 GPU feature extraction, original prepared 224/448; cuDNN TF32 enabled, matmul TF32 disabled"}
BENCH_IDS=("DINOv2_Base","DINOv2_Small","Full_noKD","Full_KD")
BENCH_N=10
BENCH_WARM=30
BENCH_REPS=100
BENCH_THREADS=4
BENCH_PHOTO_ID="img_005b7b36f63ed93c"
BENCH_PHOTO_SHA={224:"58bacd8613a253efd7ba2ed16c22874ba48c67557cba6af2c7e94a5fd52d59b5",448:"cf640b369dcd4d45039a7ff85ca04cb655e927428611efa6c5124897f0fee604"}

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


def state_hash(state):
    h=hashlib.sha256()
    for k in sorted(state):
        a=state[k].detach().cpu().contiguous().numpy()
        h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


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



def original(root):
    lock=read_json(root/"configs"/"locked_config.json")
    need(digest_json({k:v for k,v in lock.items() if k!="lock_sha256"})==lock["lock_sha256"],
         "Original locked configuration hash mismatch.")
    art={k.replace("\\","/"):v for k,v in lock["artifact_sha256"].items()}
    need(sha(root/"models"/"M0_lr.joblib")==art["models/M0_lr.joblib"],"Original M0 artifact mismatch.")
    need(sha(root/"inference"/"furniture_inference.py")==EXPECTED_INFERENCE_SHA,"Original inference source hash mismatch.")
    spec=lock["baseline_selection"]["M0"]
    need(not spec["clip"],"Expected original DINOv2-only Base baseline.")
    cfg=read_json(root/"configs"/"training_config.json")
    return lock,cfg,spec


def import_fi(root):
    sys.path.insert(0,str(root/"inference"))
    import furniture_inference as fi
    need(Path(fi.__file__).resolve()==(root/"inference"/"furniture_inference.py").resolve(),
         "Wrong original inference module.")
    return fi


def import_packages(gpu):
    # Fresh CPU workers use the same 4 intra-op and 1 inter-op threads as Comment 4.
    threads=1 if gpu else BENCH_THREADS
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]=str(threads)
    if not gpu:
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
    import importlib.util
    missing=[m for m in ("torch","torchvision","transformers","numpy","PIL","sklearn","joblib","threadpoolctl")
             if importlib.util.find_spec(m) is None]
    need(not missing,"Missing dependencies: "+", ".join(missing))
    import torch,torchvision,transformers,numpy as np,sklearn,joblib
    import PIL
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if gpu:
        need(torch.cuda.is_available(),"CUDA unavailable. Use your benchmark GPU environment.")
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.set_float32_matmul_precision("highest")
    env={"python":platform.python_version(),"torch":str(torch.__version__),"torchvision":torchvision.__version__,
         "transformers":transformers.__version__,"numpy":np.__version__,"sklearn":sklearn.__version__,
         "joblib":joblib.__version__,"pillow":PIL.__version__,"device":"cuda" if gpu else "cpu",
         "cpu":platform.processor(),"processor_identifier":os.environ.get("PROCESSOR_IDENTIFIER",""),
         "logical_cpus":os.cpu_count(),"platform":platform.platform(),"threads":torch.get_num_threads(),
         "interop_threads":torch.get_num_interop_threads()}
    if gpu:env.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    return torch,np,env


def prepared_photo(pre,row,res,torch,np):
    from PIL import Image
    blob=pre.read(row[f"path_{res}"])
    with Image.open(io.BytesIO(blob)) as im:
        need(im.size==(res,res) and im.mode=="RGB",f"Expected prepared RGB {res} image: {row['image_id']}")
        arr=np.asarray(im).copy()
    x0,y0,x1,y1=[int(row[f"content_{c}_{res}"]) for c in ("x0","y0","x1","y1")]
    need(0<=x0<x1<=res and 0<=y0<y1<=res,"Invalid content box.")
    mask=np.ones((res,res),dtype=bool);mask[y0:y1,x0:x1]=False
    need(abs(float(mask.mean())-float(row[f"pad_fraction_{res}"]))<1e-6,"Padding metadata mismatch.")
    need(not mask.any() or bool((arr[mask]==[127,127,127]).all()),"Padding pixels mismatch.")
    return torch.from_numpy(arr).permute(2,0,1).contiguous(),hashlib.sha256(blob).hexdigest()


def load_small(fi,source,torch,device):
    model=fi.load_dino(device,str(source)).float()
    need(model.config.hidden_size==384,"Expected DINOv2-Small with 384-dimensional tokens.")
    need(not model.training and not any(p.requires_grad for p in model.parameters()),
         "DINOv2-Small feature extractor must be fully frozen.")
    return model


def extracts(fi,model,pre,metadata,indices,res,torch,np):
    cls=[];mean=[];hashes=[]
    batch_size=64 if res==224 else 16
    for start in range(0,len(indices),batch_size):
        photos=[prepared_photo(pre,metadata[i],res,torch,np) for i in indices[start:start+batch_size]]
        hashes.extend(h for _,h in photos)
        batch=torch.stack([t for t,_ in photos]).to("cuda")
        with torch.no_grad():
            c,m=fi.dino_features(model,batch)
        cls.append(c.float().cpu().numpy());mean.append(m.float().cpu().numpy())
        end=min(start+batch_size,len(indices))
        if start==0 or end==len(indices) or (start//batch_size)%10==0:
            print(f"DINOv2-Small {res}: {end}/{len(indices)} prepared photos",flush=True)
    c=np.concatenate(cls);m=np.concatenate(mean)
    need(c.shape==m.shape==(len(indices),384),"Unexpected feature shape.")
    need(np.isfinite(c).all() and np.isfinite(m).all(),"Nonfinite features.")
    return {"cls":c,"mean":m},hashes


def representation(f,rep,np):
    return np.concatenate([f["cls"],f["mean"]],axis=1) if rep=="both" else f[rep]


def new_lr(C,cw):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(),LogisticRegression(C=float(C),class_weight=cw,
                         solver="lbfgs",tol=PROTOCOL["tol"],max_iter=PROTOCOL["max_iter"]))


def fit_lr(pipe,x,y):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        pipe.fit(x,y)
    return pipe


def dev_search(features,y,fold,np):
    results=[];cache={}
    for res in PROTOCOL["resolutions"]:
        for rep in PROTOCOL["representations"]:
            x=representation(features[res],rep,np)
            for C in PROTOCOL["C_grid"]:
                for cw in PROTOCOL["class_weights"]:
                    oof=np.full(len(y),np.nan);ms=[]
                    for f in range(5):
                        tr=np.flatnonzero(fold!=f);ho=np.flatnonzero(fold==f)
                        need(len(tr)>0 and len(ho)>0,"Empty development fold.")
                        lr=fit_lr(new_lr(C,cw),x[tr],y[tr])
                        z=lr.decision_function(x[ho])
                        oof[ho]=z;ms.append(metrics(y[ho],z,np))
                    need(np.isfinite(oof).all(),"Missing OOF predictions.")
                    r={"res":res,"rep":rep,"C":C,"class_weight":cw if cw else "none"}
                    for k in ("auroc","accuracy","f1","recall","precision","specificity","ap"):
                        a=[m[k] for m in ms];r[k+"_mean"]=float(np.mean(a));r[k+"_fold_sd"]=float(np.std(a,ddof=1))
                    results.append(r);cache[(res,rep,C,cw)]=oof
            print(f"Five-fold grid complete: {res} / {rep}",flush=True)
    best=max(r["auroc_mean"] for r in results)
    eligible=[r for r in results if best-r["auroc_mean"]<=0.0001+1e-12]
    chosen=min(eligible,key=lambda r:(r["res"],{"cls":0,"mean":1,"both":2}[r["rep"]],r["C"],r["class_weight"]!="none"))
    key=(chosen["res"],chosen["rep"],chosen["C"],None if chosen["class_weight"]=="none" else chosen["class_weight"])
    for r in results:r["selected"]=r is chosen
    return results,chosen,cache[key]


def tree_hashes(path):
    return {p.relative_to(path).as_posix():sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def verify_small_lock(out,root):
    lock=read_json(out/"small_selection_lock.json")
    proto=read_json(out/"development_protocol.json")
    need(digest_json(proto["protocol"])==proto["protocol_sha256"]==lock["protocol_sha256"],"DINOv2-Small protocol mismatch.")
    need(proto["protocol"]["script_sha256"]==sha(Path(__file__).resolve()),"Experiment script changed. Do not overwrite.")
    need(digest_json({k:v for k,v in lock.items() if k!="lock_sha256"})==lock["lock_sha256"],"DINOv2-Small lock mismatch.")
    need(sha(out/"small_lr.joblib")==lock["lr_sha256"],"Locked small classifier changed.")
    need(tree_hashes(out/"small_backbone")==lock["backbone_files_sha256"],"Locked small backbone changed.")
    need(sha(out/"development_oof.csv")==lock["development_oof_sha256"],"Development predictions changed.")
    need(sha(out/"development_grid.csv")==lock["development_grid_sha256"],"Development grid changed.")
    original_lock,_,_=original(root)
    need(original_lock["lock_sha256"]==proto["protocol"]["original_lock_sha256"],"Original run differs.")
    return lock,proto


def storage(model,pipe):
    enc_count=sum(p.numel() for p in model.parameters())
    count_lr=int(pipe.named_steps["logisticregression"].coef_.size+pipe.named_steps["logisticregression"].intercept_.size)
    # An additional parameter-only estimate; the original paper used serialized weights.
    fp32_bytes=4*(enc_count+count_lr)
    return {"encoder_parameters":enc_count,"lr_parameters":count_lr,"total_parameters":enc_count+count_lr,
            "trainable_fitted_coefficients":count_lr,"estimated_fp32_parameter_mib":fp32_bytes/1024**2,
            "size_note":"FP32 parameter-only estimate, excludes scaler, buffers and serialization overhead."}


def zip_results(out,stage,subdir=None):
    base=subdir or out
    result=base/f"comment7_dinov2_small_{stage}_results.zip"
    files=list(base.glob("*.json"))+list(base.glob("*.csv"))
    if subdir:
        files += [out/"small_selection_lock.json",out/"development_protocol.json"]
    with zipfile.ZipFile(result,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            if p.is_file():z.write(p,arcname=p.name)
    return result


def bootstrap(y,category,zs,np):
    from sklearn.metrics import roc_auc_score
    rng=np.random.default_rng(PROTOCOL["bootstrap_seed"])
    strata=np.array([f"{c}_{v}" for c,v in zip(category,y)])
    groups=[np.flatnonzero(strata==s) for s in sorted(set(strata))]
    scores={n:np.empty((PROTOCOL["bootstrap_replicates"],3)) for n in zs}
    for i in range(PROTOCOL["bootstrap_replicates"]):
        ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        yy=y[ix]
        for n,z in zs.items():
            p=z[ix]>=0;tp=np.sum(p&(yy==1));fp=np.sum(p&(yy==0));fn=np.sum(~p&(yy==1))
            scores[n][i]=[(p==yy).mean(),2*tp/max(1,2*tp+fp+fn),roc_auc_score(yy,z[ix])]
    ci=[];delta=[]
    for n,z in zs.items():
        point=metrics(y,z,np)
        for j,k in enumerate(("accuracy","f1","auroc")):
            lo,hi=np.quantile(scores[n][:,j],[.025,.975])
            ci.append({"model":n,"metric":k,"point":point[k],"ci95_low":float(lo),"ci95_high":float(hi)})
    a,b="DINOv2_Small","DINOv2_Base"
    ma=metrics(y,zs[a],np);mb=metrics(y,zs[b],np)
    for j,k in enumerate(("accuracy","f1","auroc")):
        lo,hi=np.quantile(scores[a][:,j]-scores[b][:,j],[.025,.975])
        delta.append({"comparison":f"{a} - {b}","metric":k,"delta":ma[k]-mb[k],"ci95_low":float(lo),"ci95_high":float(hi)})
    return ci,delta


def gpu_stage(args):
    root=Path(args.root).resolve();out=Path(args.output).resolve()
    need(out!=root and root not in out.parents,"Output must be separate from original training directory.")
    pre=Prepared(args.preprocessed)
    try:
        need(not pre.source.is_dir() or (out!=pre.source and pre.source not in out.parents),
             "Output must be separate from preprocessed source.")
        torch,np,env=import_packages(True)
        import joblib
        print("GPU:",env["gpu"],"| CUDA",env["cuda"],flush=True)
        original_lock,cfg,base_spec=original(root)
        meta,ids,splits,y,fold,mh=verify_metadata(pre,np)
        fi=import_fi(root)
        if args.evaluate:
            lock,proto=verify_small_lock(out,root)
            need(proto["protocol"]["dataset"]==mh,"Dataset metadata changed since development lock.")
            need(proto["protocol"]["environment"]==env,"Evaluation environment differs from development environment.")
            if (out/"comment7_dinov2_small_test_results.zip").exists():
                print("Test evaluation already completed:",out/"comment7_dinov2_small_test_results.zip");return
            model=load_small(fi,out/"small_backbone",torch,"cuda")
            need(state_hash(model.state_dict())==lock["backbone_state_sha256"],"Loaded backbone state mismatch.")
            pipe=joblib.load(out/"small_lr.joblib")
            sel=lock["selected"];indices=splits["test"]
            print("FINAL LOCK VERIFIED. Evaluating only the preselected configuration on historical test.",flush=True)
            f,hashes=extracts(fi,model,pre,meta,indices,int(sel["res"]),torch,np)
            z=pipe.decision_function(representation(f,sel["rep"],np))
            original_pred=csv_rows((root/"predictions"/"test_predictions.csv").read_bytes())
            need([r["image_id"] for r in original_pred]==[ids[i] for i in indices],"Original historical predictions misaligned.")
            need(all(int(r["label"])==int(y[i]) and r["category"]==meta[i]["category"] for r,i in zip(original_pred,indices)),
                 "Historical metadata mismatch.")
            zs={"DINOv2_Small":z,"DINOv2_Base":np.array([float(r["logit_M0"]) for r in original_pred])}
            yy=y[indices]
            write_csv(out/"test_metrics.csv",[{"model":n,**metrics(yy,a,np)} for n,a in zs.items()])
            write_csv(out/"test_predictions.csv",[{"image_id":ids[i],"label":int(y[i]),"category":meta[i]["category"],
                        "small_logit":float(z[j]),"base_saved_logit":float(zs["DINOv2_Base"][j]),"prepared_sha256":hashes[j]}
                       for j,i in enumerate(indices)])
            ci,delta=bootstrap(yy,[meta[i]["category"] for i in indices],zs,np)
            write_csv(out/"test_bootstrap_ci.csv",ci);write_csv(out/"test_paired_deltas.csv",delta)
            atomic_json(out/"test_evaluation_record.json",{"small_lock_sha256":lock["lock_sha256"],"n":len(indices),
                         "original_predictions_sha256":sha(root/"predictions"/"test_predictions.csv"),"test_scope":PROTOCOL["test_scope"]})
            print("TEST COMPLETE:",zip_results(out,"test"),flush=True);return
        if not args.check and (out/"small_selection_lock.json").exists():
            verify_small_lock(out,root);print("Development selection already locked.",zip_results(out,"development"));return
        # Official weights are loaded from Hugging Face or its existing cache.
        # Model persisted locally in a new experiment directory for locked re-use.
        model=load_small(fi,CHECKPOINT,torch,"cuda")
        state_sha=state_hash(model.state_dict());params=sum(p.numel() for p in model.parameters())
        print(f"Official DINOv2-Small loaded; frozen encoder parameters {params:,}; hidden size {model.config.hidden_size}",flush=True)
        row=meta[int(splits["train"][0])]
        prepared_photo(pre,row,224,torch,np);prepared_photo(pre,row,448,torch,np)
        proto={**PROTOCOL,"script_sha256":sha(Path(__file__).resolve()),"original_lock_sha256":original_lock["lock_sha256"],
               "original_inference_sha256":EXPECTED_INFERENCE_SHA,"dataset":mh,"environment":env,
               "backbone_state_sha256":state_sha,"backbone_source_commit":getattr(model.config,"_commit_hash",None),
               "encoder_parameters":params}
        ph=digest_json(proto)
        print("Development protocol SHA-256:",ph,flush=True)
        if args.check:
            print("CHECK PASSED. No classifier training or test image access.",flush=True);return
        out.mkdir(parents=True,exist_ok=True)
        pp=out/"development_protocol.json"
        if pp.exists():need(read_json(pp)=={"protocol":proto,"protocol_sha256":ph},"Existing development protocol changed; do not overwrite.")
        else:atomic_json(pp,{"protocol":proto,"protocol_sha256":ph})
        backbone=out/"small_backbone"
        if not backbone.exists():
            tmp=out/"small_backbone_tmp"
            need(not tmp.exists(),"Incomplete backbone save exists. Contact support before modifying.")
            model.save_pretrained(tmp,safe_serialization=True)
            os.replace(tmp,backbone)
        # Confirm the persisted local backbone is identical to the one used.
        local=load_small(fi,backbone,torch,"cpu")
        need(state_hash(local.state_dict())==state_sha,"Persisted backbone differs from source.")
        del local
        dev=splits["dev"]
        features={}
        for res in PROTOCOL["resolutions"]:
            stem=out/f"dev_features_{res}"
            cache=stem.with_suffix(".npz");stamp=stem.with_suffix(".json")
            if cache.exists() and stamp.exists():
                s=read_json(stamp)
                need(s["protocol_sha256"]==ph and s["sha256"]==sha(cache),"Cached development features mismatch.")
                with np.load(cache,allow_pickle=False) as a:
                    need(list(a["image_ids"].astype(str))==[ids[i] for i in dev],"Cached development image order mismatch.")
                    features[res]={"cls":a["cls"],"mean":a["mean"]}
            else:
                feat,hashes=extracts(fi,model,pre,meta,dev,res,torch,np)
                np.savez(cache,image_ids=np.array([ids[i] for i in dev]),**feat)
                atomic_json(stamp,{"protocol_sha256":ph,"sha256":sha(cache),"image_sha256":hashes})
                features[res]=feat
        grid,selected,oof=dev_search(features,y[dev],fold[dev],np)
        final_pipe=fit_lr(new_lr(selected["C"],None if selected["class_weight"]=="none" else selected["class_weight"]),
                         representation(features[selected["res"]],selected["rep"],np),y[dev])
        temp=out/"small_lr.tmp";joblib.dump(final_pipe,temp);os.replace(temp,out/"small_lr.joblib")
        write_csv(out/"development_grid.csv",grid)
        write_csv(out/"development_oof.csv",[{"image_id":ids[i],"label":int(y[i]),"fold":int(fold[i]),"category":meta[i]["category"],
                  "logit":float(oof[j])} for j,i in enumerate(dev)])
        write_csv(out/"development_selected.csv",[selected])
        cost=storage(model,final_pipe)
        # Match the original notebook's serialized FP32 state-dict + LR joblib definition.
        size_probe=out/"_size_probe.pt"
        torch.save(model.state_dict(),size_probe)
        cost["original_notebook_serialized_size_mib"]=(size_probe.stat().st_size+(out/"small_lr.joblib").stat().st_size)/2**20
        size_probe.unlink()
        cost.update(backbone_serialized_bytes=sum(p.stat().st_size for p in backbone.rglob("*") if p.is_file()),
                    lr_serialized_bytes=(out/"small_lr.joblib").stat().st_size,
                    lr_feature_dim=int(final_pipe.named_steps["logisticregression"].coef_.shape[1]))
        atomic_json(out/"model_cost.json",cost)
        lock={"protocol_sha256":ph,"selected":selected,"backbone_state_sha256":state_sha,
              "backbone_files_sha256":tree_hashes(backbone),"lr_sha256":sha(out/"small_lr.joblib"),
              "development_oof_sha256":sha(out/"development_oof.csv"),"development_grid_sha256":sha(out/"development_grid.csv"),
              "development_count":len(dev),"test_not_evaluated_when_locked":True,"model_cost":cost}
        lock["lock_sha256"]=digest_json(lock)
        atomic_json(out/"small_selection_lock.json",lock)
        print("Selected:",selected,"\nDEVELOPMENT COMPLETE; test not accessed.",flush=True)
        print("Results ZIP:",zip_results(out,"development"),flush=True)
    finally:pre.close()


def benchmark_specs(root,out,full):
    lock,proto=verify_small_lock(out,root)
    old,cfg,base=original(root)
    selected=lock["selected"]
    # The new full model pair is seed 42 by protocol, not selected by test performance.
    full_lock=read_json(full/"final_checkpoint_lock.json")
    full_proto=read_json(full/"training_protocol.json")
    need(digest_json(full_proto["protocol"])==full_proto["protocol_sha256"]==full_lock["protocol_sha256"],
         "Full fine-tuning protocol/lock mismatch.")
    need(full_proto["protocol"]["original_lock_sha256"]==old["lock_sha256"] and
         full_proto["protocol"]["dataset"]==proto["protocol"]["dataset"],"Fine-tuned models belong to a different experiment/data.")
    def teacher(res,rep,artifact,ckpt):
        return {"model_kind":"lr","teacher":{"res":int(res),"rep":rep,"use_clip":False,
                "artifact":str(artifact),"dino_ckpt":str(ckpt),"clip_ckpt":cfg["clip_ckpt"]}}
    specs={"DINOv2_Base":teacher(base["res"],base["rep"],"models/M0_lr.joblib",cfg["dino_ckpt"]),
           "DINOv2_Small":teacher(selected["res"],selected["rep"],out/"small_lr.joblib",out/"small_backbone")}
    checks={"DINOv2_Base":sha(root/"models"/"M0_lr.joblib"),
            "DINOv2_Small":lock["lr_sha256"],"DINOv2_Small_backbone":lock["backbone_files_sha256"]}
    for method in ("Full_noKD","Full_KD"):
        r=next(r for r in full_lock["final_models"] if r["model"]==method and r["seed"]==42)
        p=full/r["file"]
        need(sha(p)==r["sha256"],f"Locked full model changed: {method}")
        specs[method]={"model_kind":"student","student":{"weights":str(p)}}
        checks[method]=r["sha256"]
    return specs,checks,lock


def benchmark_worker(args):
    root=Path(args.root).resolve()
    run=Path(args.bench_dir)
    config=read_json(run/"benchmark_config.json")
    torch,np,env=import_packages(False)
    from threadpoolctl import threadpool_limits
    fi=import_fi(root)
    pre=Prepared(args.preprocessed)
    try:
        metadata,ids,splits,y,fold,mh=verify_metadata(pre,np)
        row=metadata[int(splits["dev"][0])]
        need(row["image_id"]==BENCH_PHOTO_ID,"Benchmark development photo differs from prior Comment 4 run.")
        batch={}
        for res in (224,448):
            img,h=prepared_photo(pre,row,res,torch,np)
            need(h==BENCH_PHOTO_SHA[res],"Benchmark prepared photo hash differs from prior Comment 4 run.")
            batch[res]=img.unsqueeze(0).contiguous()
    finally:pre.close()
    raw=[];summary=[]
    with threadpool_limits(limits=BENCH_THREADS):
        for pos,name in enumerate(args.order.split(","),1):
            print(f"Session {args.session}/{BENCH_N}: {name}",flush=True)
            predictor=fi.FurniturePredictor(root,device="cpu",cfg=config["model_configurations"][name])
            if predictor.kind=="student":count=sum(p.numel() for p in predictor.net.parameters())
            else:
                count=sum(p.numel() for p in predictor.dino.parameters())+predictor.pipe.named_steps["logisticregression"].coef_.size+predictor.pipe.named_steps["logisticregression"].intercept_.size
            count=int(count)
            # Match count_and_size() in original notebook cell 42.
            size_probe=run/"_size_probe.pt"
            torch.save((predictor.net if predictor.kind=="student" else predictor.dino).state_dict(),size_probe)
            serialized_bytes=size_probe.stat().st_size
            size_probe.unlink()
            if predictor.kind!="student":
                serialized_bytes+=(root / predictor.cfg["teacher"]["artifact"]).stat().st_size
            if name=="DINOv2_Small":need(count==config["small_total_params"],"Small parameter count mismatch.")
            if name.startswith("Full_"):need(count==2972913,"Full student parameter count mismatch.")
            chosen={r:batch[r] for r in predictor.sizes}
            def call():return predictor.logits_from_tensors(chosen)
            with torch.inference_mode():
                need(np.isfinite(call()).all(),"Nonfinite model output.")
                for _ in range(BENCH_WARM):call()
                times=[]
                for j in range(BENCH_REPS):
                    t=time.perf_counter_ns();call();ms=(time.perf_counter_ns()-t)/1e6
                    times.append(ms);raw.append({"session":args.session,"order_position":pos,"model":name,"iteration":j+1,"latency_ms":ms})
            med,q1,q3=[float(np.quantile(times,q)) for q in (.5,.25,.75)]
            summary.append({"session":args.session,"model":name,"order_position":pos,"params":count,"serialized_size_mib":serialized_bytes/2**20,
                            "median_ms":med,"q1_ms":q1,"q3_ms":q3,"iqr_ms":q3-q1})
            print(f"Median {med:.3f} ms",flush=True);del predictor,chosen,call;gc.collect();time.sleep(2)
    write_csv(run/f"session_{args.session:02d}_raw.csv",raw)
    write_csv(run/f"session_{args.session:02d}_summary.csv",summary)
    atomic_json(run/f"session_{args.session:02d}_environment.json",env)


def benchmark(args):
    import numpy as np
    root=Path(args.root).resolve();out=Path(args.output).resolve();full=Path(args.finetune_output).resolve()
    specs,checks,lock=benchmark_specs(root,out,full)
    run=out/"cpu_benchmark"
    run.mkdir(exist_ok=True)
    rng=random.Random(42)
    orders=[]
    while len(orders)<BENCH_N:
        base=list(BENCH_IDS);rng.shuffle(base)
        block=[base[j:]+base[:j] for j in range(len(base))];rng.shuffle(block);orders.extend(block)
    orders=orders[:BENCH_N]
    config={"small_lock_sha256":lock["lock_sha256"],"model_configurations":specs,"artifact_hashes":checks,
            "small_total_params":lock["model_cost"]["total_parameters"],"sessions":BENCH_N,
            "warmups_per_model_session":BENCH_WARM,"timed_calls_per_model_session":BENCH_REPS,
            "threads":BENCH_THREADS,"interop_threads":1,"orders":orders,"photo_id":BENCH_PHOTO_ID,
            "photo_hashes":{str(k):v for k,v in BENCH_PHOTO_SHA.items()},
            "scope":"Original prepared uint8 batch-one tensors to raw logits; excludes model loading, decoding, preprocessing, calibration and application overhead.",
            "summary":"Median of ten independent process session medians, Q1/Q3 and IQR; near-balanced model order.",
            "student_checkpoint_selection":"Seed 42 fixed, independent of test results."}
    cp=run/"benchmark_config.json"
    if cp.exists():need(read_json(cp)==config,"Benchmark configuration changed.")
    else:atomic_json(cp,config)
    if (run/"comment7_dinov2_small_benchmark_results.zip").exists():
        print("CPU benchmark already complete:",run/"comment7_dinov2_small_benchmark_results.zip");return
    for i,order in enumerate(orders,1):
        if all((run/f"session_{i:02d}_{suffix}").exists() for suffix in ("raw.csv","summary.csv","environment.json")):
            print(f"Resume: session {i} already complete.",flush=True);continue
        cmd=[sys.executable,str(Path(__file__).resolve()),"--root",str(root),"--preprocessed",args.preprocessed,
             "--output",str(out),"--finetune-output",str(full),"--_worker","--bench-dir",str(run),
             "--session",str(i),"--order",",".join(order)]
        result=subprocess.run(cmd)
        need(result.returncode==0,f"CPU benchmark session {i} stopped. Re-run same command to resume.")
        time.sleep(2)
    raws=[];sums=[];envs=[]
    for i in range(1,BENCH_N+1):
        raws.extend(csv_rows((run/f"session_{i:02d}_raw.csv").read_bytes()))
        sums.extend(csv_rows((run/f"session_{i:02d}_summary.csv").read_bytes()))
        envs.append(read_json(run/f"session_{i:02d}_environment.json"))
    need(len(raws)==BENCH_N*BENCH_REPS*len(BENCH_IDS) and len(sums)==BENCH_N*len(BENCH_IDS),"Incomplete timing results.")
    need(all(e==envs[0] for e in envs),"CPU environment changed between timing sessions.")
    summary=[]
    for n in BENCH_IDS:
        medians=[float(r["median_ms"]) for r in sums if r["model"]==n]
        med,q1,q3=[float(np.quantile(medians,q)) for q in (.5,.25,.75)]
        rs=[r for r in sums if r["model"]==n]
        need(len({r["params"] for r in rs})==1 and len({r["serialized_size_mib"] for r in rs})==1,"Architecture/size changed across timing sessions.")
        summary.append({"model":n,"params":int(rs[0]["params"]),"serialized_size_mib":float(rs[0]["serialized_size_mib"]),
                        "sessions":len(medians),"median_cpu_ms":med,"q1_cpu_ms":q1,"q3_cpu_ms":q3,"iqr_cpu_ms":q3-q1})
    write_csv(run/"raw_timings.csv",raws);write_csv(run/"session_medians.csv",sums);write_csv(run/"cpu_benchmark_summary.csv",summary)
    atomic_json(run/"benchmark_environment.json",envs[0])
    print("CPU BENCHMARK COMPLETE:",zip_results(out,"benchmark",run),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--preprocessed",required=True);p.add_argument("--output",required=True)
    p.add_argument("--finetune-output",default=r"D:\FurniCheck_Comment7_FineTuning")
    g=p.add_mutually_exclusive_group(required=True)
    for a in ("check","train","evaluate","benchmark","_worker"):g.add_argument("--"+a,action="store_true",help=argparse.SUPPRESS if a=="_worker" else None)
    p.add_argument("--bench-dir",help=argparse.SUPPRESS);p.add_argument("--session",type=int,help=argparse.SUPPRESS);p.add_argument("--order",help=argparse.SUPPRESS)
    args=p.parse_args()
    try:
        if args._worker:benchmark_worker(args)
        elif args.benchmark:benchmark(args)
        else:gpu_stage(args)
    except KeyboardInterrupt:
        print("Interrupted. Completed cached development features/CPU sessions retained.",file=sys.stderr);return 130
    except Exception as e:
        print(f"DINOv2-SMALL STOPPED: {e}",file=sys.stderr)
        print("Send the error. Do not modify original files or change test settings.",file=sys.stderr);return 1
    return 0


if __name__=="__main__":sys.exit(main())
