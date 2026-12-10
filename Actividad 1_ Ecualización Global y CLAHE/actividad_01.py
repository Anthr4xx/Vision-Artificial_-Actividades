"""Requiere numpy, matplotlib y opencv-python."""
import argparse
import csv
import hashlib
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

# Configuración. Las máscaras PNG deben tener el mismo tamaño que su original.
ROOT = Path(__file__).resolve().parent
INPUT = next(ROOT.parent.glob("Actividad 3*")) / "datos"
OUTPUT = ROOT / "resultados"
CLIPS = [1.0, 2.0, 3.0, 4.0]
TILES = (16, 16)
MARGIN = 100


def load(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"No se pudo abrir {path}")
    return image


def measure(image, roi, background):
    signal = image[roi].astype(float)
    base = image[background].astype(float)
    cnr = abs(signal.mean() - base.mean()) / max(base.std(), 1e-9)
    residual = image.astype(np.float32) - cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1)
    return cnr, residual[background].std()


def export_metrics(output, cases, names, columns, means, scores, selected):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metricas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["imagen", "metodo", *columns])
        for case in cases:
            writer.writerows([case[0], name, *values] for name, values in zip(names, case[-1]))
    with (output / "resumen.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metodo", *columns, "puntuacion", "clahe_seleccionado"])
        writer.writerows([name, *values, score, i == selected]
                         for i, (name, values, score) in enumerate(zip(names, means, scores)))


def main():
    originals = sorted(INPUT.glob("*_original.png"))
    if not originals:
        raise FileNotFoundError(f"Sin originales en {INPUT}")
    cases = []
    for path in originals:
        image = load(path)
        roi = load(path.with_name(path.name.replace("_original", "_roi"))) > 0
        ys, xs = np.where(roi)
        crop = np.s_[max(0, ys.min()-MARGIN):ys.max()+MARGIN,
                     max(0, xs.min()-MARGIN):xs.max()+MARGIN]
        ring = cv2.dilate(roi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        background = (ring > 0) & ~roi & (image > 5)
        variants = [image, cv2.equalizeHist(image)]
        variants.extend(cv2.createCLAHE(clipLimit=v, tileGridSize=TILES).apply(image) for v in CLIPS)
        metrics = np.asarray([measure(v, roi, background) for v in variants])
        cases.append((path.stem, variants, roi, crop, metrics))

    names = ["Original", "Global", *[f"CLAHE {c:g}" for c in CLIPS]]
    means = np.stack([case[-1] for case in cases]).mean(axis=0)
    score = means[:, 0] / (1 + means[:, 1] / means[0, 1])
    choice = int(np.argmax(score[2:])) + 2
    output = OUTPUT / "primera"
    export_metrics(output, cases, names, ["cnr", "de_residuo"], means, score, choice)
    for name, variants, roi, crop, metrics in cases:
        fig, axes = plt.subplots(2, 3, figsize=(11.7, 8.3))
        fig.suptitle(name.replace("_", " ") + " | Comparación en ROI")
        for col, index in enumerate((0, 1, choice)):
            image = variants[index]
            axes[0, col].imshow(image[crop], cmap="gray", vmin=0, vmax=255)
            axes[0, col].contour(roi[crop], [.5], colors="#e37160", linewidths=.55)
            axes[0, col].set_title(f"{names[index]} · CNR {metrics[index, 0]:.3f}")
            axes[0, col].axis("off")
            axes[1, col].hist(image[roi], bins=32, range=(0, 256), density=True, color="#246981")
            axes[1, col].set(xlabel="Intensidad en la ROI", ylabel="Densidad", xlim=(0, 255))
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)



def second_run(source, output):
    """Compara tejido en todo el lote y contraste de lesión donde hay máscara."""
    import pydicom
    labels = {int(p.stem.split("_")[1]): load(p) > 0 for p in INPUT.glob("*_roi.png")}
    calc = next(ROOT.parent.glob("Actividad 2*")) / "datos" / "rois"
    known = {int(p.stem.split("_")[1]): p for p in INPUT.glob("*_original.png")}
    for name in ("05", "07"):
        masks = [pydicom.dcmread(p).pixel_array > 0 for p in calc.glob(f"mastografia_{name}_roi*.dcm")]
        if masks:
            labels[int(name)] = np.logical_or.reduce(masks)
            known[int(name)] = calc.parent / "originales" / f"mastografia_{name}_original.png"
    cases = []
    names = ["Original", "Global", *[f"CLAHE {c:g}" for c in CLIPS]]
    for path in sorted(source.glob("*_original.png")):
        image = load(path)
        number = int(path.stem.split("_")[1])
        same = number in known and hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(known[number].read_bytes()).digest()
        label = labels.get(number) if same else None
        if label is not None and image.shape != label.shape:
            raise ValueError(f"Geometría incompatible: {path.name}")
        scale = min(1, 1600/max(image.shape))
        size = tuple(round(v*scale) for v in image.shape[::-1])
        gray = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            raise ValueError(f"Sin región mamaria: {path.name}")
        breast = (ids == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        interior = cv2.erode(breast, np.ones((7, 7), np.uint8)) > 0
        roi = cv2.resize(label.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)>0 if label is not None else None
        ring = ((cv2.dilate(roi.astype(np.uint8), np.ones((31,31),np.uint8))>0) & ~roi & interior
                if roi is not None else None)
        versions = [gray, cv2.equalizeHist(gray)]
        versions.extend(cv2.createCLAHE(c, TILES).apply(gray) for c in CLIPS)
        metrics = []
        for version in versions:
            f = version.astype(np.float32)
            residual = f - cv2.GaussianBlur(f,(0,0),1)
            cnr = (abs(f[roi].mean()-f[ring].mean()) / max(f[ring].std(),1e-5)
                   if roi is not None and ring.any() and roi.any() else np.nan)
            metrics.append((float(f[interior].std()), float(residual[interior].std()), float(cnr)))
        cases.append((path.stem, versions, interior, roi, np.asarray(metrics)))
    if not cases:
        raise FileNotFoundError(f"Sin PNG en {source}")
    measurements = np.stack([c[-1] for c in cases])
    roi_count = sum(bool(np.isfinite(c[-1][0,2])) for c in cases)
    m = measurements.mean(axis=0)
    if roi_count:
        m[:,2] = np.nanmean(measurements[:,:,2],axis=0)
    contrast = m[:,2] if roi_count else m[:,0]
    score = contrast / (1 + m[:,1] / max(m[0,1], 1e-5))
    chosen = int(np.argmax(score[2:])) + 2
    export_metrics(output, cases, names, ["de_tejido", "de_residuo", "cnr"], m, score, chosen)
    for name, versions, tissue, roi, values in cases:
        fig,axes=plt.subplots(2,3,figsize=(11.7,8.3),gridspec_kw={"height_ratios":[2.8,1]})
        fig.suptitle(name.replace("_"," ")+" | imagen e histograma del tejido")
        for k,j in enumerate((0,1,chosen)):
            axes[0,k].imshow(versions[j],cmap="gray",vmin=0,vmax=255)
            if roi is not None:
                axes[0,k].contour(roi,[.5],colors="#e97658",linewidths=.7)
            cnr = f" · CNR {values[j,2]:.2f}" if np.isfinite(values[j,2]) else ""
            axes[0,k].set_title(names[j]+cnr)
            axes[0,k].axis("off")
            axes[1,k].hist(versions[j][tissue],bins=32,range=(0,256),color="#246981",density=True)
            axes[1,k].set(xlim=(0,255),xlabel="Intensidad",ylabel="Densidad")
        fig.tight_layout(rect=(.02,.03,.98,.94));fig.savefig(output / f"{name}.png", dpi=150);plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--segunda", action="store_true", help="Analiza los PNG aportados.")
    parser.add_argument("--png", type=Path, default=ROOT.parent / "PNG")
    args = parser.parse_args()
    if args.segunda:
        second_run(args.png, OUTPUT / "segunda")
    else:
        main()
