"""Dependencias: torch, torchvision, OpenCV, scikit-learn y matplotlib."""
from pathlib import Path
import copy
import csv
import json
import os
import re
import urllib.request
import zipfile
from collections import defaultdict

# Configuración
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / ".datos" / "all-mias"
CACHE = ROOT.parent / ".datos"
PATCH = 128
FOLDS, EPOCHS, BATCH, SEED = 5, 8, 32, 42
LR, FINE_LR, FINE_EPOCHS = .001, .00005, 4
CLIP, TILE = 2., (8, 8)
EVIDENCE = CACHE / "mias_experimento.json"
REUSE_RESULTS = True
DEVICE, THREADS = "auto", 3  # "cpu" también está soportado.

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def prepare_data():
    if (DATA / "Info.txt").exists():
        return
    archive = DATA.parent / "mias.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        url = "https://www.kaggle.com/api/v1/datasets/download/kmader/mias-mammography"
        urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as source:
        names = [n for n in source.namelist() if n.startswith("all-mias/")]
        source.extractall(DATA.parent, members=names)
    if not (DATA / "Info.txt").is_file():
        raise FileNotFoundError(f"Coloca los PGM y el Info.txt de mini-MIAS en {DATA}")


def patches():
    entries = defaultdict(list)
    for line in (DATA / "Info.txt").read_text(encoding="latin-1").splitlines():
        tokens = line.split()
        if tokens and re.fullmatch("mdb[0-9]+", tokens[0]):
            entries[tokens[0]].append(tokens[1:])
    rng = np.random.default_rng(SEED)
    x, y, groups = [], [], []
    excluded = 0
    for name, rows in sorted(entries.items()):
        image = cv2.imdecode(np.fromfile(DATA / f"{name}.pgm", np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"No se pudo abrir {name}")
        height, width = image.shape
        radius = PATCH // 2
        centers = []
        for row in rows:
            if len(row) >= 6 and all(v.isdigit() for v in row[3:6]):
                cx, cy = int(row[3]), height - 1 - int(row[4])
                centers.append((cx, cy))
        if not centers:
            if any(row[1] != "NORM" for row in rows):
                excluded += 1
                continue
            for _ in range(1_000):
                cx, cy = rng.integers(radius, [width-radius+1, height-radius+1])
                candidate = image[cy-radius:cy+radius, cx-radius:cx+radius]
                if (candidate > 15).mean() > .94:
                    centers.append((int(cx), int(cy)))
                    break
            if not centers:
                excluded += 1
                continue
        padded = np.pad(image, radius, mode="reflect")
        for cx, cy in centers:
            x.append(padded[cy:cy+PATCH, cx:cx+PATCH])
            y.append(int(rows[0][1] != "NORM"))
            # mini-MIAS numera las dos mamografías consecutivas de cada mujer.
            groups.append((int(name[3:])-1)//2)
    return np.asarray(x), np.asarray(y), np.asarray(groups), excluded


def tensor(images, imagenet):
    x = torch.from_numpy(images.copy()).float().unsqueeze(1) / 255.
    if imagenet:
        mean = torch.tensor([.485, .456, .406])[None, :, None, None]
        sd = torch.tensor([.229, .224, .225])[None, :, None, None]
        x = (x.expand(-1, 3, -1, -1) - mean) / sd
    return x


def backbone():
    weights = EfficientNet_B0_Weights.DEFAULT
    local = CACHE / Path(weights.url).name
    model = efficientnet_b0(weights=None if local.is_file() else weights)
    if local.is_file():
        model.load_state_dict(torch.load(local, map_location="cpu", weights_only=True))
    return model


def small():
    return nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16),
                         nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                         nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))


def batches(x, y, indices, shuffle=False):
    return DataLoader(TensorDataset(x[indices], torch.as_tensor(y[indices]).float()),
                      batch_size=BATCH, shuffle=shuffle)


@torch.inference_mode()
def predict(model, loader, dev):
    model.eval()
    return np.concatenate([model(x.to(dev)).flatten().sigmoid().cpu().numpy() for x, _ in loader])


def train(model, x, y, tr, va, dev, tune=False):
    model.to(dev)
    history, best = [], (-1, None)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(y[tr] == 0).sum() / y[tr].sum()], device=dev))
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=FINE_LR if tune else LR)
    for _ in range(FINE_EPOCHS if tune else EPOCHS):
        model.train()
        if tune:
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        losses = []
        for data, target in batches(x, y, tr, True):
            optim.zero_grad(set_to_none=True)
            error = loss(model(data.to(dev)).flatten(), target.to(dev))
            error.backward()
            optim.step()
            losses.append(float(error.detach()))
        p = predict(model, batches(x, y, va), dev)
        auc = roc_auc_score(y[va], p)
        history.append((np.mean(losses), auc))
        if auc > best[0]:
            best = (auc, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[1])
    return history, best[0]


@torch.inference_mode()
def features(x, dev):
    net = backbone().to(dev).eval()
    return torch.cat([net.avgpool(net.features(b.to(dev))).flatten(1).cpu()
                      for b in x.split(BATCH)])


def comparison(images, y, groups, dev):
    gray, rgb = tensor(images, False), tensor(images, True)
    vectors = features(rgb, dev)
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    records = []
    for fold, (trainval, te) in enumerate(splitter.split(images, y, groups), 1):
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED+fold)
        t, v = next(inner.split(images[trainval], y[trainval], groups[trainval]))
        tr, va = trainval[t], trainval[v]
        assert not (set(groups[te]) & set(groups[tr]) or set(groups[va]) & set(groups[tr])
                    or set(groups[te]) & set(groups[va]))
        states, outputs = {}, {}

        def run(strategy, gray_x, rgb_x, vectors_x, seed):
            torch.manual_seed(seed)
            if strategy == "CNN propia":
                model, x = small(), gray_x
            else:
                model, x = nn.Linear(vectors_x.shape[1], 1), vectors_x
            hist, val = train(model, x, y, tr, va, dev)
            if strategy == "Ajuste fino":
                base = backbone()
                base.requires_grad_(False)
                base.features[-2:].requires_grad_(True)
                base.classifier = nn.Sequential(copy.deepcopy(model).cpu())
                model, x = base, rgb_x
                hist_tail, val = train(model, x, y, tr, va, dev, True)
                hist += hist_tail
            return hist, val, predict(model, batches(x, y, te), dev)

        for strategy in ("CNN propia", "EfficientNet fijo", "Ajuste fino"):
            outputs[strategy] = run(strategy, gray, rgb, vectors, SEED+fold)
            states[strategy] = outputs[strategy][1]
        winner = max(states, key=states.get)
        enhanced = np.array([cv2.createCLAHE(CLIP, TILE).apply(im) for im in images])
        g2, r2 = tensor(enhanced, False), tensor(enhanced, True)
        v2 = features(r2, dev) if winner != "CNN propia" else None
        outputs["Selección + CLAHE"] = run(winner, g2, r2, v2, SEED+fold)
        print(f"Partición {fold} | validación {states} | CLAHE con {winner}", flush=True)
        records.append((te, outputs, winner))
    return records


def export_results(y, groups, excluded, records, dev):
    catalog = defaultdict(list)
    all_predictions = defaultdict(list)
    histories = defaultdict(list)
    for test, systems, chosen in records:
        for name, (history, _, p) in systems.items():
            p = np.asarray(p)
            truth = y[test]
            tn, fp, fn, tp = confusion_matrix(truth, p >= .5, labels=[0, 1]).ravel()
            catalog[name].append([tp/(tp+fn), tn/(tn+fp), roc_auc_score(truth, p)])
            all_predictions[name].append((truth, p))
            histories[name].append(history)
            if name == chosen:
                catalog["Selección sin CLAHE"].append(catalog[name][-1])
    output = ROOT / "resultados"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metricas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        metrics = ["sensibilidad", "especificidad", "auc"]
        writer.writerow(["estrategia", *(f"{m}_{stat}" for stat in ("media", "de") for m in metrics)])
        for name, values in catalog.items():
            writer.writerow([name, *np.mean(values, axis=0), *np.std(values, axis=0)])
    with (output / "metricas_por_particion.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["estrategia", "particion", "sensibilidad", "especificidad", "auc"])
        for name, values in catalog.items():
            writer.writerows([name, i, *row] for i, row in enumerate(values, 1))
    with (output / "historial.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["estrategia", "particion", "epoca", "perdida", "auc_validacion"])
        for name, folds in histories.items():
            for i, history in enumerate(folds, 1):
                writer.writerows([name, i, epoch, *values] for epoch, values in enumerate(history, 1))
    (output / "configuracion.json").write_text(json.dumps(dict(
        parches=len(y), positivos=int(y.sum()), grupos=len(set(groups)), excluidas=excluded,
        dispositivo=dev, semilla=SEED, seleccion_por_particion=[r[2] for r in records],
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5))
    for label, histories_fold in histories.items():
        for one in histories_fold:
            arr = np.asarray(one)
            for ax, col in zip(axes, (0, 1)):
                ax.plot(np.arange(1,len(one)+1),arr[:,col],alpha=.14,
                        color=f"C{list(histories).index(label)}")
        length = min(map(len,histories_fold))
        arr=np.mean([h[:length] for h in histories_fold],axis=0)
        for ax, col in zip(axes, (0, 1)):
            ax.plot(np.arange(1,length+1), arr[:,col], label=label,
                    color=f"C{list(histories).index(label)}")
        pairs=all_predictions[label]
        fpr,tpr,_=roc_curve(np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]))
        axes[2].plot(fpr,tpr,label=label)
    axes[0].set(xlabel="Época", ylabel="BCE ponderada",title="Entrenamiento")
    axes[1].set(xlabel="Época", ylabel="AUC",title="Validación interna")
    axes[2].set(xlabel="1 − especificidad",ylabel="Sensibilidad",title="ROC · predicciones fuera de muestra")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "curvas_y_roc.png", dpi=160)
    plt.close(fig)


def main():
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(1)
    dev = DEVICE if DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    prepare_data()
    images, y, groups, excluded = patches()
    config = dict(patch=PATCH, folds=FOLDS, epochs=EPOCHS, batch=BATCH, seed=SEED,
                  lr=LR, fine_lr=FINE_LR, fine_epochs=FINE_EPOCHS, clip=CLIP, tile=list(TILE),
                  cases=len(y), device=dev)
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8")) if REUSE_RESULTS and EVIDENCE.exists() else {}
    if evidence.get("config") == config:
        records = [(np.asarray(test), values, winner) for test, values, winner in evidence["records"]]
    else:
        records = comparison(images, y, groups, dev)
        serial = [(test.tolist(), {n: [hist, auc, pred.tolist()] for n, (hist, auc, pred) in values.items()}, winner)
                  for test, values, winner in records]
        EVIDENCE.write_text(json.dumps(dict(config=config, records=serial)), encoding="utf-8")
    export_results(y, groups, excluded, records, dev)


if __name__ == "__main__":
    main()
