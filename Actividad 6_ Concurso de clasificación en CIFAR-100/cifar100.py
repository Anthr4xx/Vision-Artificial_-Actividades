"""Actividad 6. Adaptación de linea_base_mnist.py, Keras 3 + PyTorch.

Un solo archivo: configuración, datos, CNN, experimentos, análisis y gráficas.
Entrena A/B con validación; prueba se reserva para el comando final.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import shutil

ROOT = Path(__file__).resolve().parent
STATE = Path(os.environ.get("CIFAR_STATE", ROOT.parent / ".datos" / "cifar100"))
# 1. Backend: siempre antes de importar keras. Cachés portables dentro del paquete.
os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("KERAS_HOME", str(STATE / "datos" / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(STATE / "entorno" / "matplotlib"))

# Modifica estos valores o usa los argumentos CLI (CLI tiene prioridad).
CONFIG = dict(epochs=30, batch_size=64, learning_rate=0.001, filters=[64, 128, 256],
              kernel_size=3, dense_units=128, dropout=0.3, l2=0.0001,
              batchnorm=True, augmentation="flip", optimizer="adam", seed=42,
              validation_fraction=0.1, schedule=True, clipnorm=1.0, threads=4, device="auto")
NAMES = "apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly camel can castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup dinosaur dolphin elephant flatfish forest fox girl hamster house kangaroo keyboard lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle mountain mouse mushroom oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail snake spider squirrel streetcar sunflower sweet_pepper table tank telephone television tiger tractor train trout tulip turtle wardrobe whale willow_tree wolf woman worm".split()
GROUPS = ["aquatic_mammals", "fish", "flowers", "food_containers", "fruit_and_vegetables",
          "household_electrical_devices", "household_furniture", "insects", "large_carnivores",
          "large_man-made_outdoor_things", "large_natural_outdoor_scenes", "large_omnivores_and_herbivores",
          "medium_mammals", "non-insect_invertebrates", "people", "reptiles", "small_mammals",
          "trees", "vehicles_1", "vehicles_2"]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def runtime():
    import numpy as np
    import torch
    requested=CONFIG["device"]
    if requested=="cuda" and not torch.cuda.is_available():
        raise ValueError("Se pidió GPU CUDA pero PyTorch no la detecta. Revisa instalación y controlador.")
    selected="cuda" if requested!="cpu" and torch.cuda.is_available() else "cpu"
    os.environ["KERAS_TORCH_DEVICE"]=selected
    import keras
    import matplotlib
    matplotlib.use("Agg")
    torch.set_num_threads(CONFIG["threads"])
    print("Dispositivo:", selected, torch.cuda.get_device_name(0) if selected=="cuda" else "CPU")
    return np, keras, torch


def versions():
    return {"python": platform.python_version(), **{
        p: importlib.metadata.version(p) for p in
        ["keras", "torch", "numpy", "matplotlib", "scikit-learn", "opencv-python-headless"]}}


def build_model(cfg, channels):
    """4. CNN de bloques Conv -> BN -> ReLU -> Pool; cabezal compacto."""
    import keras
    from keras import layers, regularizers
    keras.utils.set_random_seed(cfg["seed"])
    net = [keras.Input(shape=(32, 32, channels))]
    if cfg["augmentation"] == "flip":
        # La magnitud Sobel es escalar: no hay signo/orientación que corregir.
        net.append(layers.RandomFlip("horizontal", seed=cfg["seed"]))
    reg = regularizers.L2(cfg["l2"]) if cfg["l2"] else None
    for i, f in enumerate(cfg["filters"]):
        net.append(layers.Conv2D(f, cfg["kernel_size"], padding="same",
                                use_bias=not cfg["batchnorm"], kernel_regularizer=reg,
                                name=f"conv_{i+1}"))
        if cfg["batchnorm"]:
            net.append(layers.BatchNormalization(name=f"bn_{i+1}"))
        net.extend([layers.Activation("relu"), layers.MaxPooling2D(2)])
    net.append(layers.GlobalAveragePooling2D())
    if cfg["dense_units"]:
        net.append(layers.Dense(cfg["dense_units"], activation="relu", kernel_regularizer=reg))
    net.extend([layers.Dropout(cfg["dropout"], seed=cfg["seed"]),
                layers.Dense(100, activation="softmax")])
    model = keras.Sequential(net)
    trainable = sum(int(keras.ops.size(w)) for w in model.trainable_weights)
    if trainable > 1_000_000:
        raise ValueError(f"{trainable:,} parámetros entrenables exceden 1 000 000.")
    # 5. Compilación: etiquetas enteras, no se necesita one-hot.
    opt = (keras.optimizers.Adam if cfg["optimizer"] == "adam" else keras.optimizers.SGD)
    kwargs = dict(learning_rate=cfg["learning_rate"], clipnorm=cfg["clipnorm"])
    if cfg["optimizer"] == "sgd":
        kwargs.update(momentum=0.9, nesterov=True)
    model.compile(optimizer=opt(**kwargs), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def architecture(model):
    import keras
    rows = []
    for layer in model.layers:
        shape = tuple(layer.output.shape)
        rows.append(dict(layer=layer.name, type=type(layer).__name__, shape=str(shape),
                         params=layer.count_params(),
                         trainable=sum(int(keras.ops.size(w)) for w in layer.trainable_weights)))
    return dict(layers=rows, total=model.count_params(),
                trainable=sum(r["trainable"] for r in rows),
                nontrainable=sum(r["params"]-r["trainable"] for r in rows))


def inputs(rgb, variant, split):
    """3. RGB [0,1] y canal Sobel almacenado una sola vez por partición."""
    import numpy as np
    import cv2
    x = rgb.astype("float32") / 255.0
    if variant == "A":
        return x
    cache = STATE / "datos" / f"sobel_magnitud_v1_{split}.npy"
    if not cache.exists():
        # Luminancia RGB; escala fija teórica, sin estadísticas de prueba.
        feature = np.empty((*rgb.shape[:3], 1), dtype="float32")
        for i, im in enumerate(x):
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            feature[i, ..., 0] = np.sqrt(gx*gx + gy*gy) / (4 * np.sqrt(2))
        np.save(cache, feature)
    feature = np.load(cache, mmap_mode="r")
    if feature.shape != (*rgb.shape[:3], 1):
        raise ValueError("Caché Sobel incompatible. No reutilizar datos de otra fuente.")
    return np.concatenate([x, feature], axis=-1)


def curves(history, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key, title in zip(axes, ["loss", "accuracy"], ["Pérdida", "Accuracy top-1"]):
        ep = range(1, len(history[key])+1)
        ax.plot(ep, history[key], label="Entrenamiento")
        ax.plot(ep, history["val_"+key], label="Validación")
        ax.set(xlabel="Época", ylabel=title, title=title)
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def compare(args, cfg):
    import numpy as np
    import keras
    import torch
    from sklearn.model_selection import train_test_split
    if (STATE / "resultados" / "evaluacion_prueba.json").exists():
        raise ValueError("La prueba ya fue abierta: no continuar selección de hiperparámetros en este concurso.")
    out = STATE / "resultados" / args.run
    out.mkdir(exist_ok=False)  # Nunca sobrescribir una iteración.
    write_json(out / "config.json", cfg)
    # 2. Datos: el cargador entrega prueba, pero aquí no se analiza ni se usa.
    (rgb, labels), _ = keras.datasets.cifar100.load_data(label_mode="fine")
    y = labels.ravel()
    tr, va = train_test_split(np.arange(len(y)), test_size=cfg["validation_fraction"],
                              random_state=cfg["seed"], stratify=y)
    np.savez(out / "particion.npz", train=tr, validation=va)
    info = dict(config=cfg, versions=versions(), hardware=dict(platform=platform.platform(),
                cuda=torch.cuda.is_available(), device=os.environ["KERAS_TORCH_DEVICE"],
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                models={}, status="entrenando")
    write_json(out / "experimento.json", info)
    for variant, channels in [("A", 3), ("B", 4)]:
        keras.backend.clear_session()
        model = build_model(cfg, channels)
        model.summary()
        lines = []
        model.summary(print_fn=lambda line: lines.append(line))
        (out / f"arquitectura_{variant}.txt").write_text("\n".join(lines), encoding="utf-8")
        x = inputs(rgb, variant, "train")
        callbacks = [keras.callbacks.ModelCheckpoint(str(out / f"modelo_{variant}.keras"),
                     monitor="val_loss", save_best_only=True),
                     keras.callbacks.CSVLogger(str(out / f"historial_{variant}.csv"))]
        if cfg["schedule"]:
            callbacks.append(keras.callbacks.LearningRateScheduler(
                lambda epoch: cfg["learning_rate"] * 0.5 * (1 + np.cos(np.pi * epoch / cfg["epochs"]))))
        # 6. Mismos índices, épocas y política de selección para ambos modelos.
        start = time.perf_counter()
        hist = model.fit(x[tr], y[tr], validation_data=(x[va], y[va]),
                         epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                         callbacks=callbacks, shuffle=True, verbose=2).history
        best_epoch = int(np.argmin(hist["val_loss"])) + 1
        best = keras.models.load_model(out / f"modelo_{variant}.keras")
        val = best.evaluate(x[va], y[va], batch_size=cfg["batch_size"], verbose=0, return_dict=True)
        info["models"][variant] = dict(channels=channels, architecture=architecture(model),
             epochs_executed=len(hist["loss"]), best_epoch=best_epoch,
             validation={k: float(v) for k,v in val.items()}, history=hist,
             seconds=time.perf_counter()-start)
        curves(hist, out / f"curvas_{variant}.png")
        write_json(out / "experimento.json", info)
        del x, best, model
    info["status"] = "completo"
    write_json(out / "experimento.json", info)
    print(f"Comparación guardada en {out}. Elige por validación; prueba permanece reservada.")
    export_results(args.run)


def error_analysis(rgb, y, pred, coarse, out, variant):
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=np.arange(100))
    normalized = cm / cm.sum(axis=1, keepdims=True)
    mapping = [int(coarse[np.flatnonzero(y == i)[0]]) for i in range(100)]
    order = np.argsort(mapping, kind="stable")
    np.save(out / f"confusion_{variant}.npy", cm)
    fig, ax = plt.subplots(figsize=(15, 13))
    image = ax.imshow(normalized[order][:, order], vmin=0, vmax=1, cmap="magma")
    ax.set_xticks(range(100), [NAMES[i] for i in order], rotation=90, fontsize=5)
    ax.set_yticks(range(100), [NAMES[i] for i in order], fontsize=5)
    for boundary in range(5, 100, 5):
        ax.axhline(boundary-.5, color="white", lw=.3); ax.axvline(boundary-.5, color="white", lw=.3)
    ax.set(xlabel="Predicción", ylabel="Clase real", title=f"Modelo {variant}: confusión normalizada por fila, orden por superclase")
    fig.colorbar(image, ax=ax, label="Fracción de imágenes de la clase real")
    fig.tight_layout(); fig.savefig(out / f"confusion_{variant}.png", dpi=220); plt.close(fig)
    pairs = [(int(cm[i,j]), i, j) for i in range(100) for j in range(100) if i != j and cm[i,j]]
    pairs.sort(reverse=True)
    top = [dict(real=NAMES[i], predicted=NAMES[j], count=n,
                same_superclass=mapping[i]==mapping[j]) for n,i,j in pairs[:10]]
    with (out / f"exactitud_clases_{variant}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["clase", "superclase", "aciertos", "total", "recall"])
        writer.writerows([NAMES[i], GROUPS[mapping[i]], int(cm[i,i]), int(cm[i].sum()), normalized[i,i]] for i in range(100))
    wrong = np.flatnonzero(pred != y)
    # Ejemplos deterministas, priorizando los pares más frecuentes.
    ids = []
    for _,i,j in pairs[:10]:
        ids.extend(np.flatnonzero((y==i) & (pred==j))[:1].tolist())
    ids.extend([int(i) for i in wrong if int(i) not in ids][:12-len(ids)])
    if ids:
        fig, axes = plt.subplots(3, 4, figsize=(10, 8))
        for ax in axes.ravel(): ax.axis("off")
        for ax, idx in zip(axes.ravel(), ids[:12]):
            ax.imshow(rgb[idx], interpolation="nearest")
            ax.set_title(f"Real: {NAMES[y[idx]]}\nPred: {NAMES[pred[idx]]}\n" +
                         ("Misma superclase" if mapping[y[idx]]==mapping[pred[idx]] else "Otra superclase"), fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"errores_{variant}.png", dpi=160); plt.close(fig)
    recalls = np.diag(normalized)
    within = sum(int(cm[i,j]) for i in range(100) for j in range(100) if i!=j and mapping[i]==mapping[j])
    return dict(accuracy=float(np.mean(y==pred)), top_pairs=top,
                best=[dict(class_name=NAMES[i], recall=float(recalls[i])) for i in np.argsort(-recalls, kind="stable")[:5]],
                worst=[dict(class_name=NAMES[i], recall=float(recalls[i])) for i in np.argsort(recalls, kind="stable")[:5]],
                errors_within_superclass=within, errors_between_superclasses=int(len(wrong))-within,
                evaluated_images=len(y), examples=ids[:12])


def finalize(args):
    import numpy as np
    import keras
    out = STATE / "resultados" / args.run
    info = json.loads((out / "experimento.json").read_text(encoding="utf-8"))
    if info["status"] != "completo": raise ValueError("La comparación A/B no terminó.")
    marker = STATE / "resultados" / "evaluacion_prueba.json"
    frozen = dict(run=args.run, winner=args.winner, status="iniciada", models={})
    for v in ["A", "B"]:
        frozen["models"][v] = hashlib.sha256((out / f"modelo_{v}.keras").read_bytes()).hexdigest()
    # Reserva exclusiva: impide seleccionar nuevas configuraciones con prueba.
    with marker.open("x", encoding="utf-8") as f: json.dump(frozen, f, indent=2)
    print(f"Selección congelada: {args.run}, modelo final {args.winner}.")
    try:
        _, (rgb, labels) = keras.datasets.cifar100.load_data(label_mode="fine")
        _, (_, coarse) = keras.datasets.cifar100.load_data(label_mode="coarse")
        y = labels.ravel(); coarse = coarse.ravel()
        analyses = {}
        for variant in ["A", "B"]:
            model = keras.models.load_model(out / f"modelo_{variant}.keras")
            x = inputs(rgb, variant, "test")
            # 7. Una sola inferencia por modelo; todas las métricas se derivan de ella.
            probabilities = model.predict(x, batch_size=info["config"]["batch_size"], verbose=1)
            pred = np.argmax(probabilities, axis=1)
            np.savez_compressed(out / f"predicciones_{variant}.npz", y=y, pred=pred, probabilities=probabilities)
            analyses[variant] = error_analysis(rgb, y, pred, coarse, out, variant)
            del model, x
        frozen.update(status="completa", analysis=analyses)
        write_json(marker, frozen)
    except Exception as exc:
        frozen.update(status="fallida", error=str(exc))
        write_json(marker, frozen)
        raise
    export_results(args.run)
    print(f"Accuracy final ({args.winner}): {analyses[args.winner]['accuracy']:.4f}")


def export_results(run):
    source = STATE / "resultados" / run
    output = ROOT / "resultados" / run
    output.mkdir(parents=True, exist_ok=True)
    marker = STATE / "resultados" / "evaluacion_prueba.json"
    final = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    info = json.loads((source / "experimento.json").read_text(encoding="utf-8"))
    artifacts = ("*.png", "*.csv", "arquitectura_*.txt", "experimento.json",
                 "config.json", "confusion_*.npy", "predicciones_*.npz")
    for pattern in artifacts:
        for path in source.glob(pattern):
            if path.resolve() != (output / path.name).resolve():
                shutil.copy2(path, output / path.name)
    analysis = final.get("analysis", {}) if final.get("run") == run else {}
    if analysis:
        write_json(output / "evaluacion_prueba.json", final)
    with (output / "metricas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modelo", "canales", "parametros_entrenables", "epocas", "accuracy_val", "accuracy_prueba"])
        for name, model in info["models"].items():
            writer.writerow([name, model["channels"], model["architecture"]["trainable"],
                             model["epochs_executed"], model["validation"]["accuracy"],
                             analysis.get(name, {}).get("accuracy")])
    print(f"Resultados: {output}")


def analytic_architecture(cfg, channels):
    """Conteo teórico usado solo para el reporte preliminar sin backend."""
    rows=[]; size=32; c=channels
    def add(name, shape, n=0, t=None):
        rows.append(dict(layer=name, shape=f"(None, {shape})",params=n,trainable=n if t is None else t))
    if cfg["augmentation"]=="flip": add("random_flip",f"32, 32, {c}")
    for i,f in enumerate(cfg["filters"]):
        n=cfg["kernel_size"]**2*c*f+(0 if cfg["batchnorm"] else f)
        add(f"conv_{i+1}",f"{size}, {size}, {f}",n)
        if cfg["batchnorm"]: add(f"bn_{i+1}",f"{size}, {size}, {f}",4*f,2*f)
        add("relu",f"{size}, {size}, {f}"); size//=2
        add("max_pooling",f"{size}, {size}, {f}"); c=f
    add("global_average_pooling",str(c))
    if cfg["dense_units"]:
        d=cfg["dense_units"]; add("dense_relu",str(d),(c+1)*d); c=d
    add("dropout",str(c)); add("dense_softmax","100",(c+1)*100)
    return dict(layers=rows,total=sum(r["params"] for r in rows),
                trainable=sum(r["trainable"] for r in rows),nontrainable=sum(r["params"]-r["trainable"] for r in rows))


def parser():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("mode",choices=["check","compare","final"],nargs="?")
    ap.add_argument("--run", help="Nombre del experimento")
    ap.add_argument("--winner",choices=["A","B"],default="A")
    for key in ["epochs","batch_size","kernel_size","dense_units","seed","threads"]:
        ap.add_argument("--"+key.replace("_","-"),type=int,default=CONFIG[key])
    for key in ["learning_rate","dropout","l2","validation_fraction","clipnorm"]:
        ap.add_argument("--"+key.replace("_","-"),type=float,default=CONFIG[key])
    ap.add_argument("--filters",nargs="+",type=int,default=CONFIG["filters"])
    for key in ["batchnorm","schedule"]:
        ap.add_argument("--"+key,action=argparse.BooleanOptionalAction,default=CONFIG[key])
    ap.add_argument("--augmentation",choices=["none","flip"],default=CONFIG["augmentation"])
    ap.add_argument("--optimizer",choices=["adam","sgd"],default=CONFIG["optimizer"])
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default=CONFIG["device"])
    return ap


def main():
    args=parser().parse_args()
    marker = STATE / "resultados" / "evaluacion_prueba.json"
    final = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    args.run = args.run or (final.get("run") if args.mode is None else None) or "exp01"
    cfg={k:getattr(args,k) for k in CONFIG}
    if not args.run or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run):
        raise ValueError("run debe contener solo letras ASCII, números, guion o guion bajo.")
    if not 1<=cfg["epochs"]<=30: raise ValueError("Épocas: 1 a 30.")
    if not 1<=len(cfg["filters"])<=5 or min(cfg["filters"])<1: raise ValueError("Usa de 1 a 5 bloques con filtros positivos.")
    if cfg["kernel_size"]<1 or cfg["kernel_size"]%2==0: raise ValueError("Kernel positivo impar.")
    if cfg["batch_size"]<1 or cfg["threads"]<1 or cfg["dense_units"]<0: raise ValueError("Lote e hilos positivos; dense_units >= 0.")
    if not 0<=cfg["dropout"]<1 or not 0.02<=cfg["validation_fraction"]<=0.4: raise ValueError("Dropout [0,1), validación [0.02,0.4].")
    if cfg["learning_rate"]<=0 or cfg["clipnorm"]<=0 or cfg["l2"]<0: raise ValueError("lr y clipnorm positivos; L2 >= 0.")
    for folder in ["datos","resultados"]: (STATE/folder).mkdir(parents=True,exist_ok=True)
    if args.mode is None and final.get("status") == "completa" and final.get("run") == args.run:
        export_results(args.run)
        return
    CONFIG["threads"]=cfg["threads"]
    CONFIG["device"]=cfg["device"]
    np,keras,torch=runtime()
    if args.mode=="check":
        print("Versiones:",versions()); print("Backend:",keras.backend.backend(),"CUDA:",torch.cuda.is_available())
        for v,c in [("A",3),("B",4)]:
            m=build_model(cfg,c); m.summary()
            a=architecture(m); theoretical=analytic_architecture(cfg,c)
            assert (a["total"],a["trainable"])==(theoretical["total"],theoretical["trainable"])
            sample=np.zeros((2,32,32,c),dtype="float32")
            probabilities=m.predict(sample,verbose=0)
            assert probabilities.shape==(2,100) and np.allclose(probabilities.sum(axis=1),1,atol=1e-5)
            result=m.train_on_batch(sample,np.array([0,99]),return_dict=True)
            assert all(np.isfinite(x) for x in result.values())
            actual_device=m.trainable_weights[0].value.device.type
            assert actual_device==os.environ["KERAS_TORCH_DEVICE"]
            print("Pesos y cálculo verificados en:",actual_device)
            print(v,"correcto: forward/backprop sintéticos; no se utilizó CIFAR de prueba.")
    elif args.mode=="compare": compare(args,cfg)
    elif args.mode=="final": finalize(args)
    else:
        experiment = STATE / "resultados" / args.run / "experimento.json"
        if not experiment.exists():
            compare(args, cfg)
        info = json.loads(experiment.read_text(encoding="utf-8"))
        if info["status"] != "completo":
            raise ValueError("La comparación anterior no terminó. Usa otro nombre de corrida.")
        args.winner = max(info["models"], key=lambda v: info["models"][v]["validation"]["accuracy"])
        finalize(args)


if __name__=="__main__":
    try: main()
    except (ValueError,FileExistsError,FileNotFoundError) as error:
        print(f"ERROR: {error}",file=sys.stderr); sys.exit(1)
