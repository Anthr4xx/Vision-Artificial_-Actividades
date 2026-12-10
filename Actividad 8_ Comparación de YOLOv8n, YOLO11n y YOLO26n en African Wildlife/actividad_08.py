"""Requiere ultralytics >= 8.4.19. Python 3.11+ recomendado."""
import argparse
import os
from pathlib import Path

# Configuración. El protocolo del curso fija CPU, 320 px, lote 16 y semilla 0.
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / ".datos"
MODELS = ("yolov8n", "yolo11n", "yolo26n")
EPOCHS = 20  # Alternativa de la consigna para CPU; 30 es el protocolo principal.
RUNS = ROOT.parent / ".datos" / ("entrenamientos_yolo" if EPOCHS == 20 else "yolo_30_epocas")
IMAGE_SIZE, BATCH, SEED = 320, 16, 0
THREADS = 6
os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNS / "config"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))

import csv
import shutil
import json
import platform
import time
import urllib.request
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils.metrics import ConfusionMatrix
from ultralytics.utils.torch_utils import get_flops

NAMES = ["buffalo", "elephant", "rhino", "zebra"]


def dataset():
    if not (DATA_ROOT / "images" / "test").is_dir():
        archive = DATA_ROOT / "african-wildlife.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            urllib.request.urlretrieve(
                "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip",
                archive,
            )
        with zipfile.ZipFile(archive) as source:
            source.extractall(DATA_ROOT)
    path = RUNS / "african-wildlife.yaml"
    path.write_text(yaml.safe_dump(dict(path=str(DATA_ROOT), train="images/train",
                                        val="images/val", test="images/test", names=NAMES)))
    return str(path)


def train(name, data):
    directory = RUNS / name
    best = directory / "weights" / "best.pt"
    meta = directory / "training.json"
    if meta.is_file() and best.is_file():
        return best, json.loads(meta.read_text())
    start = time.perf_counter()
    last = directory / "weights" / "last.pt"
    previous_seconds = 0.
    if last.is_file():
        with (directory / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            previous_seconds = float(rows[-1]["time"])
        model = YOLO(str(last))
        model.train(resume=True, device="cpu", workers=0)
    else:
        model = YOLO(str(RUNS / (name + ".pt")))
        model.train(data=data, epochs=EPOCHS, imgsz=IMAGE_SIZE, batch=BATCH, seed=SEED,
                    device="cpu", workers=0, patience=0, project=str(RUNS), name=name,
                    exist_ok=True, optimizer="auto")
    info = dict(minutes=(time.perf_counter() - start + previous_seconds) / 60,
                optimizer=type(model.trainer.optimizer).__name__,
                params=sum(p.numel() for p in model.model.parameters()),
                gflops=get_flops(model.model, imgsz=IMAGE_SIZE))
    meta.write_text(json.dumps(info))
    return best, info


def evaluate(name, data, weights, info):
    model = YOLO(str(weights))
    common = dict(data=data, imgsz=IMAGE_SIZE, batch=BATCH, device="cpu", workers=0,
                  plots=True, project=str(RUNS / name), exist_ok=True)
    val = model.val(split="val", name="val", conf=.001, **common)
    test = model.val(split="test", name="test", conf=.001, **common)
    matrix = model.val(split="test", name="confusion", conf=.25, **common)
    info["matrix"] = matrix.confusion_matrix.matrix.tolist()
    box = val.box
    threshold = float(box.px[np.argmax(box.f1_curve.mean(axis=0))])
    info["operation"] = [
        [conf, float(np.interp(conf, box.px, box.p_curve.mean(axis=0))),
         float(np.interp(conf, box.px, box.r_curve.mean(axis=0)))]
        for conf in (threshold, .25)
    ]
    for key, result in (("val", val), ("test", test)):
        b = result.box
        info[key] = [float(v) for v in (b.mp, b.mr, b.map50, b.map75, b.map)]
        info["ap_" + key] = b.all_ap.tolist()
        info["classes_" + key] = b.ap_class_index.tolist()
    info.update(benchmark(name, weights))
    return info


def split_images(split):
    return sorted(p for p in (DATA_ROOT / "images" / split).iterdir()
                  if p.is_file() and p.suffix.lower().lstrip(".") in IMG_FORMATS)


def benchmark(name, weights):
    model = YOLO(str(weights))
    layer_count = len(list(model.model.modules()))
    images = split_images("test")
    kwargs = dict(imgsz=IMAGE_SIZE, device="cpu", conf=.25, verbose=False)
    if not images:
        raise FileNotFoundError("No hay imágenes de prueba para medir latencia.")
    model.predict(str(images[0]), **kwargs)
    times, examples = [], {}
    confusion = ConfusionMatrix(names=dict(enumerate(NAMES)), task="detect")
    for path in images:
        result = model.predict(str(path), **kwargs)[0]
        times.append([result.speed[key] for key in ("preprocess", "inference", "postprocess")])
        gt = read_targets(result.orig_shape, path)
        detections = dict(cls=result.boxes.cls.cpu(), bboxes=result.boxes.xyxy.cpu(),
                          conf=result.boxes.conf.cpu())
        batch = dict(cls=torch.tensor([c for c, _ in gt]),
                     bboxes=torch.from_numpy(np.asarray([box for _, box in gt], np.float32).reshape(-1, 4)))
        confusion.process_batch(detections, batch, conf=.25, iou_thres=.45)
        if len(examples) < 3:
            find_errors(result, gt, examples, name)
    return dict(ms=np.asarray(times).mean(axis=0).tolist(), errors=examples, layers=layer_count,
                benchmark_matrix=confusion.matrix.tolist())


def read_targets(shape, path):
    labels = DATA_ROOT / "labels" / "test" / (path.stem + ".txt")
    gt = []
    height, width = shape
    for line in labels.read_text().splitlines() if labels.exists() else []:
        c, x, y, w, h = map(float, line.split())
        gt.append((int(c), np.array([(x-w/2)*width, (y-h/2)*height,
                                      (x+w/2)*width, (y+h/2)*height])))
    return gt


def find_errors(result, gt, examples, model_name):
    from PIL import Image, ImageDraw
    _, width = result.orig_shape
    pred = [(int(c), box) for c, box in zip(result.boxes.cls.cpu().numpy(),
                                           result.boxes.xyxy.cpu().numpy())]

    def iou(a, b):
        intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
        return intersection / max((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - intersection, 1)

    ordered = sorted(
        [(iou(a, b), i, j) for i, (c, a) in enumerate(gt)
         for j, (d, b) in enumerate(pred) if c == d], reverse=True
    )
    matched_gt, matched_pred = set(), set()
    for overlap, i, j in ordered:
        if overlap >= .5 and i not in matched_gt and j not in matched_pred:
            matched_gt.add(i)
            matched_pred.add(j)
    categories = {
        "Falsa alarma": len(matched_pred) < len(pred),
        "Objeto omitido": len(matched_gt) < len(gt),
        "Caja mal localizada": any(.1 <= value < .5 and i not in matched_gt and j not in matched_pred
                                   for value, i, j in ordered),
    }
    for category, present in reversed(tuple(categories.items())):
        if present and category not in examples:
            im = Image.fromarray(result.orig_img[:, :, ::-1])
            draw = ImageDraw.Draw(im)
            for group, color in ((gt, "#56ed8a"), (pred, "#ff7967")):
                for c, box in group:
                    draw.rectangle(tuple(box), outline=color, width=max(2, width // 200))
                    draw.text(tuple(box[:2]), NAMES[c], fill=color, stroke_width=1)
            out = RUNS / "errors" / (model_name + "_" + category + ".png")
            out.parent.mkdir(exist_ok=True)
            im.thumbnail((900, 900))
            im.save(out)
            examples[category] = str(out.relative_to(RUNS))
            break


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return platform.processor() or platform.machine()


def cpu_cores():
    import psutil
    return psutil.cpu_count(logical=False) or "sin dato"


def export_results(results):
    output = ROOT / "resultados"
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluaciones.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    with (output / "metricas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modelo", "particion", "precision", "recall", "map50", "map75", "map50_95",
                         "capas", "parametros", "gflops", "minutos", "optimizador", "ms_pre", "ms_inferencia",
                         "ms_post", "ms_total"])
        for name, values in results.items():
            for split in ("val", "test"):
                writer.writerow([name, split, *values[split], values.get("layers"), values["params"],
                                 values["gflops"], values["minutes"], values["optimizer"], *values["ms"],
                                 sum(values["ms"])])
    with (output / "ap_por_clase.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modelo", "particion", "clase", *(f"ap_{v:.2f}" for v in np.linspace(.5,.95,10))])
        for name, values in results.items():
            for split in ("val", "test"):
                writer.writerows([name, split, NAMES[c], *ap]
                                 for c, ap in zip(values["classes_" + split], values["ap_" + split]))
    with (output / "umbrales.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modelo", "confianza", "precision", "recall"])
        for name, values in results.items():
            writer.writerows([name, *row] for row in values["operation"])
    for name, values in results.items():
        model_output = output / name
        model_output.mkdir(exist_ok=True)
        shutil.copy2(RUNS / name / "results.csv", model_output / "historial.csv")
        for split in ("val", "test", "confusion"):
            for path in (RUNS / name / split).glob("*.png"):
                shutil.copy2(path, model_output / f"{split}_{path.name}")
        for label, path in values["errors"].items():
            source = RUNS / path
            if source.is_file():
                shutil.copy2(source, model_output / (label.lower().replace(" ", "_") + ".png"))
    (output / "configuracion.json").write_text(json.dumps(dict(
        cpu=cpu_name(), nucleos=cpu_cores(), hilos=os.cpu_count(), python=platform.python_version(),
        pytorch=torch.__version__, ultralytics=ultralytics.__version__, epocas=EPOCHS,
        imgsz=IMAGE_SIZE, lote=BATCH, semilla=SEED,
        imagenes={split: len(split_images(split)) for split in ("train", "val", "test")},
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 5.5))
    for name, info in results.items():
        ap = np.array(info["ap_test"])
        axes[0].plot(np.linspace(.5, .95, 10), ap.mean(axis=0), "o-", label=name)
        axes[1].plot(info["classes_test"], ap[:, 0], "o-", label=name)
        axes[2].plot(info["classes_test"], ap.mean(axis=1), "o-", label=name)
    for ax, label in zip(axes, ("mAP por IoU", "AP50 por clase", "AP50-95 por clase")):
        ax.set_title(label)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_xlabel("IoU")
    for ax in axes[1:]:
        ax.set_xticks(range(4), NAMES, rotation=40)
    save(fig, "ap_por_iou_y_clase.png")
    fig, axes = plt.subplots(2, 3, figsize=(11.7, 8.3))
    for name, info in results.items():
        with (RUNS / name / "results.csv").open() as stream:
            history = list(csv.DictReader(stream))
        for ax, key in zip(axes.flat, ("train/box_loss", "train/cls_loss", "train/dfl_loss",
                                       "metrics/mAP50-95(B)", "metrics/recall(B)")):
            if key in history[0]:
                label = f"{name} (L1)" if name == "yolo26n" and key == "train/dfl_loss" else name
                ax.plot([int(row["epoch"]) for row in history], [float(row[key]) for row in history], label=label)
            ax.set_title("Regresión auxiliar: DFL o L1" if key == "train/dfl_loss" else key)
            ax.set_xlabel("Época")
        axes[1, 2].scatter(sum(info["ms"]), info["test"][-1], label=name)
    axes[1, 2].set(xlabel="Tiempo CPU (ms/imagen)", ylabel="mAP50-95")
    for ax in axes.flat:
        if ax.has_data():
            ax.legend(fontsize=8)
    save(fig, "entrenamiento_y_latencia.png")


def main():
    parser = argparse.ArgumentParser(description="Entrena y exporta métricas y gráficas de YOLO.")
    parser.add_argument("--benchmark", action="store_true",
                        help="Actualizar latencia y ejemplos después de entrenar los tres modelos.")
    args = parser.parse_args()
    if EPOCHS not in (20, 30):
        raise ValueError("La consigna permite 20 o 30 épocas.")
    torch.set_num_threads(THREADS)
    RUNS.mkdir(parents=True, exist_ok=True)
    data = None
    results = {}
    for name in MODELS:
        cache = RUNS / name / "evaluation.json"
        if cache.exists():
            results[name] = json.loads(cache.read_text(encoding="utf-8"))
            if args.benchmark:
                results[name].update(benchmark(name, RUNS / name / "weights" / "best.pt"))
                cache.write_text(json.dumps(results[name], ensure_ascii=False), encoding="utf-8")
            continue
        if args.benchmark:
            raise FileNotFoundError(f"No hay evaluación guardada de {name}")
        if data is None:
            data = dataset()
        weights, info = train(name, data)
        results[name] = evaluate(name, data, weights, info)
        cache.write_text(json.dumps(results[name], ensure_ascii=False), encoding="utf-8")
    export_results(results)


if __name__ == "__main__":
    main()
