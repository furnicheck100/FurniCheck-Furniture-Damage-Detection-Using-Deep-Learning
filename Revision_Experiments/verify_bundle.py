"""Verify the delivered archival snapshot without loading or training any model."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import sys

ROOT=Path(__file__).resolve().parent
def rows(rel):
    with (ROOT/rel).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def require(ok,label):
    if not ok:
        raise RuntimeError(label)

def main():
    manifest=rows("SHA256_MANIFEST.csv")
    require(len({x["path"] for x in manifest})==len(manifest),"Duplicate manifest paths")
    for r in manifest:
        f=ROOT/r["path"]
        require(f.is_file(),"Missing "+r["path"])
        require(f.stat().st_size==int(r["bytes"]),"Size mismatch "+r["path"])
        require(hashlib.sha256(f.read_bytes()).hexdigest()==r["sha256"],"Hash mismatch "+r["path"])
    timings=rows("01_CPU_Benchmark/results/raw_timings.csv")
    pairs=Counter((r["session"],r["model"]) for r in timings)
    require(len(pairs)==50 and set(pairs.values())=={100},"Original benchmark session count")
    follow=rows("04_DINOv2_Small/results/03_benchmark/raw_timings.csv")
    pairs=Counter((r["session"],r["model"]) for r in follow)
    require(len(pairs)==40 and set(pairs.values())=={100},"Follow-up benchmark session count")
    cg=rows("02_GradCAM_and_Error_Analysis/results/original_numeric/gradcam_per_image.csv")
    require(len(cg)==222 and len({r["image_id"] for r in cg})==222,"Grad-CAM sample count")
    require(sum(r["saved_outcome"]=="FN" for r in cg)==15,"Historical missed damage count")
    require(sum(r["category"]=="chair" and r["saved_outcome"]=="FN" for r in cg)==8,"Historical chair error count")
    for p in ("03_MobileNetV3_Full_FineTuning/results/02_test/test_predictions.csv","04_DINOv2_Small/results/02_test/test_predictions.csv"):
        require(len(rows(p))==222,"Historical test prediction count "+p)
    prefix="05_Additional_60_Image_Test/"
    m=rows(prefix+"results/manifest.csv")
    require(len(m)==60 and len({r["image_id"] for r in m})==60,"Additional set count")
    require(len({r["sha256"] for r in m})==60 and len({r["prepared_pixel_sha256"] for r in m})==60,"Additional set exact hashes")
    require(sorted(Counter((r["category"],r["condition"]) for r in m).values())==[10]*6,"Additional set balance")
    require(len(rows(prefix+"results/near_duplicate_candidates.csv"))==0,"Additional near duplicate flags")
    pred=rows(prefix+"results/external_predictions.csv")
    require(len(pred)==60 and {r["image_id"] for r in pred}=={r["image_id"] for r in m},"Additional predictions")
    for mid,n in (("M0",57),("M1",57),("M2",58),("M3",56),("M4",55)):
        require(sum(r["label"]==r["pred_"+mid+"_at_050"] for r in pred)==n,mid+" accuracy")
    require(sum(r["label"]==r["pred_M4_at_048"] for r in pred)==56,"M4 deployment accuracy")
    accepted=[r for r in pred if r["decision_M5"] in ("Good","Damaged")]
    require(len(accepted)==49,"M5 coverage")
    require(sum((r["decision_M5"]=="Damaged")==bool(int(r["label"])) for r in accepted)==46,"M5 accepted accuracy")
    require(not any(r["decision_M5"]=="Good" and r["label"]=="1" for r in accepted),"M5 accepted missed damage count")
    primary=rows("08_Dataset_Metadata/primary_1500_image_ids_labels.csv")
    require(len(primary)==1500 and len({r["image_id"] for r in primary})==1500,"Primary metadata IDs")
    require(Counter(r["split"] for r in primary)=={"train":1050,"val":228,"test":222},"Primary split counts")
    require(Counter((r["category"],r["label"]) for r in primary)=={("chair","0"):249,("chair","1"):250,("sofa","0"):250,("sofa","1"):250,("table","0"):250,("table","1"):251},"Primary category/label counts")
    additional=rows("08_Dataset_Metadata/additional_60_image_ids_labels.csv")
    require({(r["image_id"],r["category"],r["label"]) for r in additional}=={(r["image_id"],r["category"],r["label"]) for r in m},"Additional metadata consistency")
    require("relative_path" not in m[0] and "relative_path" not in pred[0],"Public filename redaction")
    require(sum(r["saved_outcome"]=="FP" for r in cg)==24,"Historical false alarm count")
    print(f"PASS: {len(manifest)} archived files verified, 10 CPU sessions per benchmark, 222 historical test records, 8 chair misses, 60 additional-set records.")
    print("PASS: 1,500 primary IDs and labels; 60 final additional IDs and labels; 24 historical false alarms.")
    print("NOTE: additional image source URLs are not documented; source independence is unverified.")
    print("No model training or inference was performed.")

if __name__=="__main__":
    try: main()
    except (OSError,ValueError,RuntimeError,KeyError) as e:
        print("FAIL:",e,file=sys.stderr);sys.exit(1)
