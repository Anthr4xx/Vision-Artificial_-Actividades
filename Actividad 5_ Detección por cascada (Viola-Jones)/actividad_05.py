"""Dependencias: numpy, pydicom, opencv-python, scikit-learn y matplotlib."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import re

# Configuración
ROOT = Path(__file__).resolve().parent
CBIS = Path(os.environ.get("CBIS_ROOT", ROOT.parents[3] / "CBIS"))
FULL = CBIS / "1. DESCARGA" / "1. FLATTENED" / "CBIS_FULL_FLAT"
BOXES = CBIS / "2. PREPROCESAMIENTO" / "Binarizacion y deteccion de mama completa" / "breast_bboxes.csv"
DENSITY_CSV = CBIS / "JPEG_cbis-ddsm-breast-cancer-image-dataset" / "versions" / "1" / "csv"
SIZE, WINDOW, SEED = 320, 24, 42
IMAGES_PER_DENSITY = {"Training": 24, "Test": 12}
STAGES, TREES = 3, 24
KEEP_POS = .98
CLIP, TILE = 2., (8, 8)
MATCH_IOU, NMS_IOU = .50, .35

import cv2
import numpy as np
import pydicom
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def density_values():
    mapping = {}
    for path in sorted(DENSITY_CSV.glob("calc_case_description_*_set.csv")):
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                name = row["image file path"].split("/")[0] + ".dcm"
                mapping[name] = int(row["breast density"])
    return mapping


def read(dataset):
    ds = pydicom.dcmread(dataset)
    pixels = ds.pixel_array
    if ds.PhotometricInterpretation == "MONOCHROME1":
        pixels = int(pixels.max()) - pixels.astype(np.int32)
    gray = cv2.resize(pixels.astype(np.float32),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    # Un mismo mapeo base para las ramas globales de preprocesamiento.
    lo, hi = np.percentile(gray, (.5, 99.5))
    return np.clip((gray-lo) * 255/max(hi-lo,1), 0, 255).astype(np.uint8)


def select():
    density = density_values()
    buckets = defaultdict(list)
    with BOXES.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = row["full_file"]
            if not name.startswith("Calc-") or name not in density or row["flag"]!="ok":
                continue
            split = name.split("-")[1].split("_")[0]
            if split not in IMAGES_PER_DENSITY or not (FULL / name).is_file():
                continue
            label = "Densa (3–4)" if density[name] >= 3 else "Grasa/poco densa (1–2)"
            width, height = int(row["img_w"]), int(row["img_h"])
            box = [float(row[k])*SIZE/d for k,d in zip(
                ("bb_xmin","bb_ymin","bb_xmax","bb_ymax"),(width,height,width,height))]
            buckets[split,label].append((name,np.rint(box).astype(int),label))
    rng=np.random.default_rng(SEED)
    samples={}
    for split, count in IMAGES_PER_DENSITY.items():
        samples[split]=[]
        for label in ("Grasa/poco densa (1–2)","Densa (3–4)"):
            candidates=buckets[split,label]
            picks=rng.choice(len(candidates),count,replace=False)
            samples[split].extend(candidates[i] for i in picks)
    train_patients={re.search(r"P_\d+", name).group() for name,_,_ in samples["Training"]}
    test_patients={re.search(r"P_\d+", name).group() for name,_,_ in samples["Test"]}
    if train_patients & test_patients:
        raise ValueError("Los pacientes deben ser disjuntos entre entrenamiento y prueba.")
    return {split:[(name, read(FULL/name), box, label) for name,box,label in items]
            for split,items in samples.items()}


def windows():
    for height in (128, 176, 224, 272, 320):
        for width in (64, 96, 128, 160, 192, 224, 272):
            for y in sorted(set(list(range(0,SIZE-height+1,32))+[SIZE-height])):
                for x in sorted(set(list(range(0,SIZE-width+1,32))+[SIZE-width])):
                    yield x,y,x+width,y+height


def iou(boxes, target):
    tl=np.maximum(boxes[:,:2],target[:2])
    br=np.minimum(boxes[:,2:],target[2:])
    common=np.maximum(0,br-tl).prod(axis=1)
    areas=(boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    return common/np.maximum(areas+(target[2:]-target[:2]).prod()-common,1)


def haar(patch):
    integral=cv2.integral(patch.astype(np.float32)/255.)
    out=[]
    for span in (4,8,12):
        for y in range(0,WINDOW-span+1,4):
            for x in range(0,WINDOW-span+1,4):
                half=span//2
                block=integral[y:y+span+1:half,x:x+span+1:half]
                contrast=np.diff(np.diff(block,axis=0),axis=1)/(half*half)
                a,b,c,d=contrast.ravel()
                out.extend((a+c-b-d,a+b-c-d,a+d-b-c))
    return out


def lbp(patch):
    center=patch[1:-1,1:-1]
    code=np.zeros_like(center)
    for bit,(dy,dx) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
        code |= ((patch[dy:dy+WINDOW-2,dx:dx+WINDOW-2]>=center).astype(np.uint8)<<bit)
    return np.concatenate([np.bincount(block.ravel(),minlength=256)/block.size
                           for row in np.array_split(code,2) for block in np.array_split(row,2,axis=1)])


def images_for(image, enhanced):
    return cv2.createCLAHE(CLIP,TILE).apply(image) if enhanced else image


def feature_matrix(image, candidates, method):
    descriptor=haar if method=="Haar" else lbp
    return np.asarray([descriptor(cv2.resize(image[y1:y2,x1:x2],(WINDOW,WINDOW),interpolation=cv2.INTER_AREA))
                       for x1,y1,x2,y2 in candidates],dtype=np.float32)


def fit(samples,candidates,method,enhanced):
    rng=np.random.default_rng(SEED)
    features,targets=[],[]
    for _,gray,target,_ in samples:
        image=images_for(gray,enhanced)
        scores=iou(candidates,target)
        good=np.flatnonzero(scores>=.70)
        bad=np.flatnonzero(scores<.30)
        good=rng.choice(good,min(15,len(good)),replace=False)
        bad=rng.choice(bad,min(110,len(bad)),replace=False)
        chosen=np.r_[target[None,:],candidates[good],candidates[bad]]
        features.append(feature_matrix(image,chosen,method))
        targets.extend([1]*(len(good)+1)+[0]*len(bad))
    return fit_stages(np.concatenate(features), np.array(targets))


def fit_stages(x, y):
    active=np.arange(len(y))
    cascade=[]
    for stage in range(STAGES):
        subset=y[active]
        if len(np.unique(subset))<2:
            break
        tree=DecisionTreeClassifier(max_depth=1,random_state=SEED)
        learner=AdaBoostClassifier(estimator=tree,n_estimators=TREES,random_state=SEED+stage)
        learner.fit(x[active],subset)
        confidence=learner.decision_function(x[active])
        cutoff=float(np.quantile(confidence[subset==1],1-KEEP_POS))
        active=active[confidence>=cutoff]
        cascade.append((learner,cutoff,len(active)))
    return cascade


def detect(image, candidates, method, cascade):
    return proposals_from_features(feature_matrix(image,candidates,method), candidates, cascade)


def proposals_from_features(x, candidates, cascade):
    active=np.arange(len(x))
    confidence=np.zeros(len(x))
    for model,threshold,_ in cascade:
        if not len(active):
            break
        score=model.decision_function(x[active])
        confidence[active]+=score-threshold
        active=active[score>=threshold]
    ordered=active[np.argsort(-confidence[active])]
    chosen=[]
    while len(ordered):
        first=ordered[0]
        chosen.append(first)
        ordered=ordered[1:]
        ordered=ordered[iou(candidates[ordered],candidates[first])<NMS_IOU]
    return candidates[chosen]


def write_metrics(output, columns, rows, filename="metricas.csv"):
    output.mkdir(parents=True, exist_ok=True)
    with (output / filename).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def export_results(samples, rows, details):
    output = ROOT / "resultados" / "primera"
    write_metrics(output, ["rasgo", "clahe", "densidad", "imagenes", "recuperadas", "omitidas",
                           "falsos_positivos", "fp_por_imagen", "etapas"], rows)
    fig,axes=plt.subplots(2,6,figsize=(14,6))
    n=len(samples["Test"])//2
    for i,index in enumerate((0,n)):
        name,gray,target,label=samples["Test"][index]
        for j,ax in enumerate(axes[i]):
            method,enhanced=(("Haar",False),("Haar",True),("LBP",False),("LBP",True))[j-2] if j>=2 else ("",j==1)
            ax.imshow(images_for(gray,enhanced),cmap="gray",vmin=0,vmax=255)
            ax.set_title(("Original","CLAHE")[j] if j<2 else f"{method} · {'CLAHE' if enhanced else 'original'}",fontsize=9)
            x1,y1,x2,y2=target
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color="#68f095",linewidth=1))
            if j>=2:
                for x1,y1,x2,y2 in details[method,enhanced][index]:
                    ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color="#ff6c61",linewidth=1))
            ax.axis("off")
            if j==0:
                ax.text(0,-.12,label,transform=ax.transAxes,fontsize=9)
    fig.suptitle("Propuestas (coral) y referencia del contorno mamario (verde)",fontsize=16)
    fig.tight_layout(rect=(0,.03,1,.94))
    fig.savefig(output / "propuestas.png", dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.7,5))
    labels=[f"{r[0]}{' + CLAHE' if r[1]=='Sí' else ''}\n{'Densa' if r[2].startswith('Densa') else 'Grasa'}" for r in rows]
    for ax,vals,title in ((axes[0],[r[4]/r[3] for r in rows],"Recall de mama"),
                          (axes[1],[r[7] for r in rows],"Falsas propuestas por imagen")):
        ax.bar(range(len(rows)),vals,color=["#184e77" if label.endswith("Densa") else "#52a78c" for label in labels])
        ax.set_xticks(range(len(rows)),labels,rotation=45,ha="right",fontsize=8)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output / "recall_y_falsos_positivos.png", dpi=150)
    plt.close(fig)


def main():
    samples=select()
    candidates=np.array(list(windows()))
    rows,details=[],{}
    for method in ("Haar","LBP"):
        for enhanced in (False,True):
            print(f"Entrenando {method}, CLAHE={enhanced}",flush=True)
            cascade=fit(samples["Training"],candidates,method,enhanced)
            detected=defaultdict(list)
            details[method,enhanced]=[]
            for _,gray,target,label in samples["Test"]:
                proposals=detect(images_for(gray,enhanced),candidates,method,cascade)
                details[method,enhanced].append(proposals)
                hit=int(bool(len(proposals) and np.max(iou(proposals,target))>=MATCH_IOU))
                detected[label].append((hit,len(proposals)-hit))
            for label, counts in detected.items():
                hits,fp=np.array(counts).sum(axis=0).tolist()
                n=len(counts)
                rows.append([method,"Sí" if enhanced else "No",label,n,hits,n-hits,fp,round(fp/n,2),len(cascade)])
    export_results(samples,rows,details)



def reference_box(image):
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n < 2:
        raise ValueError("No se encontró un componente mamario")
    x,y,w,h,_ = stats[1 + np.argmax(stats[1:,cv2.CC_STAT_AREA])]
    return np.asarray((x,y,x+w,y+h))


def second_run(source, output):
    files=sorted(source.glob("*.dcm"))
    if len(files) < 3:
        raise ValueError("Se requieren al menos tres mastografías")
    cases=[]
    patients=[]
    for path in files:
        metadata=pydicom.dcmread(path,stop_before_pixels=True)
        identity=re.search(r"P_\d+", str(metadata.get("PatientID","")))
        patients.append(identity.group() if identity else path.stem)
        image=read(path)
        cases.append((path.stem,image,reference_box(image)))

    candidates=np.array(list(windows()))
    methods=[(m,c) for m in ("Haar","LBP") for c in (False,True)]
    rng=np.random.default_rng(SEED)
    train_indices=[]
    train_y=[]
    for _,_,target in cases:
        overlaps=iou(candidates,target)
        good=np.flatnonzero(overlaps>=.70)
        bad=np.flatnonzero(overlaps<.30)
        good=rng.choice(good,min(15,len(good)),replace=False)
        bad=rng.choice(bad,min(110,len(bad)),replace=False)
        train_indices.append(np.r_[len(candidates),good,bad])
        train_y.append(np.r_[np.ones(len(good)+1,int),np.zeros(len(bad),int)])
    details={}
    for method,enhanced in methods:
        print(method,enhanced,flush=True)
        features=[feature_matrix(images_for(image,enhanced),np.r_[candidates,target[None,:]],method)
                  for _,image,target in cases]
        items=[]
        for i,(name,image,target) in enumerate(cases):
            train=[j for j,p in enumerate(patients) if p!=patients[i]]
            x=np.concatenate([features[j][train_indices[j]] for j in train])
            y=np.concatenate([train_y[j] for j in train])
            model=fit_stages(x,y)
            boxes=proposals_from_features(features[i][:-1],candidates,model)
            best=float(max(iou(boxes,target),default=0.))
            hit=int(best>=MATCH_IOU)
            items.append((hit,len(boxes)-hit,best,boxes))
        details[method,enhanced]=items

    rows=[]
    for m,c in methods:
        v=details[m,c]
        hits=sum(r[0] for r in v)
        fp=sum(r[1] for r in v)
        rows.append([m,"Sí" if c else "No",hits,len(v)-hits,fp,f"{fp/len(v):.2f}",
                     f"{np.mean([r[2] for r in v]):.3f}"])
    write_metrics(output, ["rasgo", "clahe", "recuperadas", "omitidas", "falsos_positivos",
                           "fp_por_imagen", "iou_maximo_medio"], rows)
    write_metrics(output, ["imagen", "rasgo", "clahe", "recuperada", "falsos_positivos", "iou_maximo"],
                  ([case[0], m, c, *item[:3]] for (m,c), items in details.items()
                   for case, item in zip(cases, items)), "metricas_por_imagen.csv")
    fig,axes=plt.subplots(2,6,figsize=(13.5,6))
    for row,i in zip(axes,(0,len(cases)-1)):
        name,image,target=cases[i]
        for j,ax in enumerate(row):
            m,c=methods[j-2] if j>=2 else ("",j==1)
            ax.imshow(images_for(image,c),cmap="gray",vmin=0,vmax=255)
            ax.set_title((name,"CLAHE")[j] if j<2 else f"{m} · {'CLAHE' if c else 'original'}",fontsize=8)
            x1,y1,x2,y2=target
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="#6bf196"))
            if j>=2:
                for x1,y1,x2,y2 in details[m,c][i][3]:
                    ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="#ff795f",linewidth=.7))
            ax.axis("off")
    fig.suptitle("Ejemplos · referencia verde y propuestas en coral")
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(output / "propuestas.png", dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.7,5.4))
    names=[m+(" + CLAHE" if c else " / original") for m,c in methods]
    for ax,k,title in zip(axes,(2,5),("Recall de localización","Falsas propuestas por imagen")):
        values=[r[k]/len(cases) if k==2 else float(r[k]) for r in rows]
        ax.bar(names,values,color=["#245977","#70a691"]*2)
        ax.set_title(title);ax.tick_params(axis="x",labelrotation=22)
    fig.tight_layout();fig.savefig(output / "recall_y_falsos_positivos.png", dpi=150);plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--segunda",action="store_true",help="Usa los DICOM aportados.")
    parser.add_argument("--dicom",type=Path,default=ROOT.parent/"DICOM")
    args=parser.parse_args()
    if args.segunda:
        second_run(args.dicom,ROOT/"resultados"/"segunda")
    else:
        main()
