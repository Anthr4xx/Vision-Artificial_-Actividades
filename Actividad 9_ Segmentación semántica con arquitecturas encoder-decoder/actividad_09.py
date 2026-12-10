"""Dependencias: torch, torchvision, segmentation-models-pytorch, OpenCV, scikit-learn y matplotlib."""
from pathlib import Path
import copy
import csv
import json
import platform
import time
import urllib.request
import zipfile

# Configuración
ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / ".datos"
DATA = CACHE / "Dataset_BUSI_with_GT"
SIZE, EPOCHS, BATCH, SEED = 256, 6, 12, 42
THRESHOLD, LR = .5, .001
DEVICE, CPU_THREADS = "auto", 3
LATENCY_REPEATS = 50
DUPLICATE_DISTANCE = 4
ARCHITECTURES = ("Unet", "UnetPlusPlus", "FPN")
ENCODERS = {
    "resnet18": "resnet18-f37072fd.pth",
    "mobilenet_v2": "mobilenet_v2-b0353104.pth",
    "resnet34": "resnet34-b627a593.pth",
}

import cv2
import numpy as np
import torch
from torch import nn
import segmentation_models_pytorch as smp
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if data is None:
        raise ValueError(f"PNG ilegible: {path}")
    return data


def phash(image):
    coef = cv2.dct(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    low = coef[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def prepare_data():
    if (DATA / "benign").is_dir() and (DATA / "malignant").is_dir():
        return
    archive = DATA.parent / "busi.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        url = "https://www.kaggle.com/api/v1/datasets/download/aryashah2k/breast-ultrasound-images-dataset"
        urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as source:
        source.extractall(DATA.parent)


def load():
    candidates = []
    for label in ("benign", "malignant"):
        for path in sorted((DATA / label).glob("*.png")):
            if "_mask" in path.stem:
                continue
            image = read(path)
            masks = [read(p) > 0 for p in path.parent.glob(f"{path.stem}_mask*.png")]
            if not masks:
                raise FileNotFoundError(f"Máscara ausente: {path}")
            union = np.logical_or.reduce(masks)
            mask = cv2.resize(union.astype(np.uint8), (SIZE,SIZE), interpolation=cv2.INTER_NEAREST)
            if not mask.any():
                continue
            gray = cv2.resize(image, (SIZE,SIZE), interpolation=cv2.INTER_AREA)
            candidates.append((gray, mask, label, path.name, phash(image)))
    if not candidates:
        raise FileNotFoundError(f"No hay imágenes segmentables en {DATA}")
    groups = list(range(len(candidates)))

    def representative(i):
        while groups[i] != i:
            i = groups[i]
        return i

    for i, item in enumerate(candidates):
        for j, earlier in enumerate(candidates[:i]):
            if (item[4] ^ earlier[4]).bit_count() <= DUPLICATE_DISTANCE:
                groups[representative(i)] = representative(j)
    clustered = {}
    for i, item in enumerate(candidates):
        clustered.setdefault(representative(i), []).append(item)
    retained = []
    for group in clustered.values():
        if len({item[2] for item in group}) == 1:
            retained.append(group[0])
    x, y, labels, names, _ = zip(*retained)
    return np.stack(x), np.stack(y).astype(bool), np.array(labels), np.array(names), len(candidates)-len(retained)


class Scans(torch.utils.data.Dataset):
    def __init__(self, x, y, ids, augment=False):
        self.x, self.y, self.ids, self.augment = x, y, ids, augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i = self.ids[index]
        x = (self.x[i].astype(np.float32)/255 - .449) / .226
        y = self.y[i].astype(np.float32)
        if self.augment and torch.rand(()) < .5:
            x, y = x[:, ::-1], y[:, ::-1]
        return torch.from_numpy(x[None].copy()), torch.from_numpy(y[None].copy()), i


def model_for(architecture, encoder, pretrained):
    path = CACHE / ENCODERS[encoder]
    local = pretrained and path.is_file()
    model = smp.create_model(architecture, encoder_name=encoder,
                             encoder_weights="imagenet" if pretrained and not local else None,
                             in_channels=3 if local else 1, classes=1)
    if local:
        model.encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.encoder.set_in_channels(1, pretrained=True)
    return model


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    records, predictions = [], {}
    for x, target, ids in loader:
        predicted = (model(x.to(device)).sigmoid().cpu() > THRESHOLD).numpy()[:, 0]
        for p, t, i in zip(predicted, target.numpy()[:, 0].astype(bool), ids.tolist()):
            tp = int(np.count_nonzero(t & p))
            fp = int(np.count_nonzero(~t & p))
            fn = int(np.count_nonzero(t & ~p))
            tn = t.size - tp - fp - fn
            records.append((i, tp/(tp+fp+fn), 2*tp/(2*tp+fp+fn), (tp+tn)/t.size))
            predictions[i] = p
    return np.array(records), predictions


def cpu_latency(model, example):
    model.to("cpu").eval()
    with torch.inference_mode():
        for _ in range(5):
            model(example)
        start = time.perf_counter()
        for _ in range(LATENCY_REPEATS):
            model(example)
    return (time.perf_counter()-start) * 1000 / LATENCY_REPEATS


def execute(config, loaders, device):
    arch, encoder, pretrained = config
    torch.manual_seed(SEED)
    model = model_for(arch, encoder, pretrained).to(device)
    tr, va, te = loaders
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    dice, bce = smp.losses.DiceLoss(mode="binary"), nn.BCEWithLogitsLoss()
    best, weights, history = -1, None, []
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = 0.
        for x, target, _ in tr:
            x, target = x.to(device), target.to(device)
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = dice(logits, target) + bce(logits, target)
            loss.backward()
            optim.step()
            total += loss.item() * len(x)
        val, _ = evaluate(model, va, device)
        score = val[:,1].mean()
        history.append((total/len(tr.dataset), score))
        if score > best:
            best = score
            weights = copy.deepcopy(model.state_dict())
        print(f"{config} | {epoch}/{EPOCHS} | IoU val={score:.3f}", flush=True)
    return dict(config=config, validation=best, history=history, weights=weights)


def test(result, loader, latency_sample, dev):
    model = model_for(*result["config"][:2], False)
    model.load_state_dict(result.pop("weights"))
    model.to(dev)
    result["test"], result["masks"] = evaluate(model, loader, dev)
    result["params"] = sum(p.numel() for p in model.parameters())
    result["latency"] = cpu_latency(model, latency_sample)


def export_results(results, best_arch, best_pretrained, x, y, labels, names, n_removed, split_sizes, median, dev):
    output = ROOT / "resultados"
    output.mkdir(parents=True, exist_ok=True)
    (output / "configuracion.json").write_text(json.dumps(dict(
        arquitectura_seleccionada=best_arch, modelo_seleccionado=best_pretrained,
        dispositivo=dev, semilla=SEED, epocas=EPOCHS, tamano=SIZE, lote=BATCH,
        excluidas=n_removed, particiones=split_sizes, mediana_area=float(median),
        python=platform.python_version(), pytorch=torch.__version__, smp=smp.__version__,
    ), indent=2, ensure_ascii=False), encoding="utf-8")

    def save(fig, filename):
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    def write_rows(filename, columns, rows):
        with (output / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)

    keys = ["arquitectura", "encoder", "imagenet"]
    write_rows("metricas.csv", keys + ["iou_validacion", "iou", "dice", "exactitud", "parametros", "latencia_ms"],
               ([*r["config"], r["validation"], *r["test"][:,1:].mean(axis=0), r["params"], r["latency"]]
                for r in results))
    write_rows("historial.csv", keys + ["epoca", "perdida", "iou_validacion"],
               ([*r["config"], epoch, *row] for r in results for epoch, row in enumerate(r["history"], 1)))
    subgroup_rows, image_rows = [], []
    for result in results:
        values = result["test"]
        ids = values[:,0].astype(int)
        small = y[ids].sum((1,2)) < median
        groups = {"benigna": labels[ids]=="benign", "maligna": labels[ids]=="malignant",
                  "pequena": small, "grande": ~small}
        for name, mask in groups.items():
            subgroup = values[mask]
            mean = subgroup[:,1:].mean(axis=0) if len(subgroup) else [None] * 3
            subgroup_rows.append([*result["config"], name, len(subgroup), *mean])
        image_rows.extend([*result["config"], names[i], labels[i], int(y[i].sum()), *row[1:]]
                          for i, row in zip(ids, values))
    write_rows("metricas_subgrupos.csv", keys + ["grupo", "imagenes", "iou", "dice", "exactitud"], subgroup_rows)
    write_rows("metricas_por_imagen.csv", keys + ["imagen", "tipo", "area_px", "iou", "dice", "exactitud"], image_rows)

    fig, axes=plt.subplots(1,2,figsize=(11.7,5))
    for result in results:
        arch, enc, pre = result["config"]
        label=f"{arch} · {enc}" + ("" if pre else " · sin ImageNet")
        h=np.array(result["history"])
        axes[0].plot(np.arange(1,EPOCHS+1),h[:,0],"o-",label=label)
        axes[1].plot(np.arange(1,EPOCHS+1),h[:,1],"o-",label=label)
    for ax,title,ylabel in zip(axes,("Entrenamiento","Validación"),("Dice + BCE","IoU medio")):
        ax.set(title=title, xlabel="Época",ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "curvas_entrenamiento.png")

    result = next(r for r in results if r["config"] == best_pretrained)
    worst = result["test"][np.argsort(result["test"][:,1])][:3]
    fig, axes = plt.subplots(3,3,figsize=(10,9))
    fig.suptitle("Errores de segmentación · modelo preentrenado seleccionado",fontsize=16)
    for row, (i,iou,_,_) in enumerate(worst):
        i=int(i)
        prediction=result["masks"][i]
        missing=np.count_nonzero(y[i]&~prediction)
        extra=np.count_nonzero(~y[i]&prediction)
        explanation="Predomina omisión de lesión" if missing>=extra else "Predomina inclusión de tejido vecino"
        for col,(data,title) in enumerate(((x[i],names[i]),(y[i],"Máscara anotada"),
                                           (prediction,f"IoU {iou:.3f} · {explanation}"))):
            axes[row,col].imshow(data,cmap="gray")
            axes[row,col].set_title(title,fontsize=8)
            axes[row,col].axis("off")
    fig.tight_layout(rect=(0,0,1,.95))
    save(fig, "ejemplos_de_error.png")


def main():
    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    dev=DEVICE if DEVICE!="auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    prepare_data()
    x,y,labels,names,removed=load()
    train_idx, held = train_test_split(np.arange(len(x)),test_size=.30,random_state=SEED,stratify=labels)
    val_idx,test_idx=train_test_split(held,test_size=.5,random_state=SEED,stratify=labels[held])
    datasets=[Scans(x,y,idx,augment=i==0) for i,idx in enumerate((train_idx,val_idx,test_idx))]
    loaders=[torch.utils.data.DataLoader(d,batch_size=BATCH,shuffle=i==0) for i,d in enumerate(datasets)]
    results=[execute((arch,"resnet18",True),loaders,dev) for arch in ARCHITECTURES]
    best_arch=max(results,key=lambda r:r["validation"])["config"][0]
    b=[execute((best_arch,enc,True),loaders,dev) for enc in ("mobilenet_v2","resnet34")]
    best_pretrained=max([*b,next(r for r in results if r["config"][0]==best_arch)],
                        key=lambda r:r["validation"])["config"]
    results+=b+[execute((*best_pretrained[:2],False),loaders,dev)]
    latency_sample=datasets[2][0][0].unsqueeze(0)
    for result in results:
        test(result,loaders[2],latency_sample,dev)
    export_results(results,best_arch,best_pretrained,x,y,labels,names,removed,list(map(len,datasets)),
                 np.median(y[train_idx].sum((1,2))),dev)


if __name__=="__main__":
    main()
