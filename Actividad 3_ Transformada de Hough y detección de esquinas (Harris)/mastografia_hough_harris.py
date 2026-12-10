"""Actividad 3. Toda la lógica de análisis vive en este módulo.

Hough explícito: cada borde vota en c = p +/- r * grad(I)/|grad(I)|.
Se conserva A[r,y,x], a diferencia de la API HoughCircles de OpenCV.
Los resultados son candidatos geométricos, no diagnósticos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from importlib import metadata
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from PIL import Image as PILImage
from scipy import ndimage as ndi


def read_gray(path):
    """Pillow admite rutas Windows con acentos; no estira el contraste por imagen."""
    with PILImage.open(path) as im:
        a = np.asarray(im)
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError(f"{path}: se requiere PNG monocromático de 8 bits (sin normalización implícita)")
    return a


def gradient_hough(image, radii, low=20, high=50):
    """Acumulador de votos enteros; misma escala, Canny y suavizado para ambas ramas."""
    smooth = cv2.GaussianBlur(image, (5, 5), 1.0)
    edges = cv2.Canny(smooth, low, high, L2gradient=True)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    yy, xx = np.nonzero(edges)
    norm = np.hypot(gx[yy, xx], gy[yy, xx])
    valid = norm > 1e-6
    yy, xx, norm = yy[valid], xx[valid], norm[valid]
    ux, uy = gx[yy, xx] / norm, gy[yy, xx] / norm
    h, w = image.shape
    acc = np.zeros((len(radii), h, w), np.uint32)
    for k, radius in enumerate(radii):
        for sign in (-1, 1):
            cx = np.rint(xx + sign * radius * ux).astype(int)
            cy = np.rint(yy + sign * radius * uy).astype(int)
            ok = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
            np.add.at(acc[k], (cy[ok], cx[ok]), 1)
    return edges, acc


def find_peaks(acc, radii, threshold, allowed=None):
    """NMS 3D y supresión espacial determinista, sin limitar el conteo a un top-N."""
    maxima = ndi.maximum_filter(acc, size=(3, 7, 7), mode="constant")
    valid = (acc >= threshold) & (acc == maxima) & (acc > 0)
    if allowed is not None:
        valid &= allowed[None, :, :]
    rr, yy, xx = np.nonzero(valid)
    order = np.lexsort((xx, yy, rr, -acc[rr, yy, xx].astype(float)))
    peaks = []
    for index in order:
        r, y, x = int(radii[rr[index]]), int(yy[index]), int(xx[index])
        # El círculo completo debe caber en el recorte.
        if x < r or y < r or x + r >= acc.shape[2] or y + r >= acc.shape[1]:
            continue
        if any((x-p[0])**2 + (y-p[1])**2 < max(6, min(r, p[2]))**2 for p in peaks):
            continue
        peaks.append((x, y, r, int(acc[rr[index], y, x])))
    return peaks


def peak_quality(acc, peaks, radii):
    """Nitidez: (pico - media del anillo 3..6 px) / pico, en su plano de radio."""
    values = []
    yy, xx = np.mgrid[-6:7, -6:7]
    ring = (xx*xx + yy*yy >= 9) & (xx*xx + yy*yy <= 36)
    for x, y, r, votes in peaks:
        if y < 6 or x < 6 or y+6 >= acc.shape[1] or x+6 >= acc.shape[2]:
            continue
        patch = acc[list(radii).index(r), y-6:y+7, x-6:x+7]
        values.append((votes-float(patch[ring].mean()))/votes)
    return float(np.mean(values)) if values else None


def harris(image, relative=0.01):
    """R=det(M)-0.04 tr(M)^2; integración gaussiana sigma=1.5."""
    gray = cv2.GaussianBlur(image.astype(np.float32)/255, (5, 5), 1)
    ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)/8
    iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)/8
    a, b, c = (ndi.gaussian_filter(z, 1.5) for z in (ix*ix, ix*iy, iy*iy))
    response = a*c-b*b-0.04*(a+c)**2
    selected = (response > max(0, float(response.max())*relative))
    selected &= response == ndi.maximum_filter(response, size=9)
    selected[:10] = selected[-10:] = False
    selected[:, :10] = selected[:, -10:] = False
    yy, xx = np.nonzero(selected)
    order = np.argsort(-response[yy, xx], kind="stable")[:150]
    return response, np.column_stack([xx[order], yy[order]])


def repeatability(image, points):
    """Control sintético: rotación 3 grados y traslación (5,-3), emparejamiento 1:1."""
    h, w = image.shape
    transform = cv2.getRotationMatrix2D((w/2, h/2), 3, 1)
    transform[:, 2] += (5, -3)
    moved = cv2.warpAffine(image, transform, (w, h), borderMode=cv2.BORDER_REFLECT)
    _, q = harris(moved)
    predicted = np.column_stack([points, np.ones(len(points))]) @ transform.T
    visible = (predicted[:, 0] >= 10) & (predicted[:, 0] < w-10) & (predicted[:, 1] >= 10) & (predicted[:, 1] < h-10)
    indices = np.flatnonzero(visible)
    pairs = []
    if len(q) and len(indices):
        distances = np.linalg.norm(predicted[indices, None, :] - q[None, :, :], axis=2)
        rows, cols = np.nonzero(distances <= 3)
        used_p, used_q = set(), set()
        for k in np.argsort(distances[rows, cols]):
            i, j = int(indices[rows[k]]), int(cols[k])
            if i not in used_p and j not in used_q:
                pairs.append((i, j)); used_p.add(i); used_q.add(j)
    errors = [float(np.linalg.norm(predicted[i]-q[j])) for i, j in pairs]
    return moved, q, predicted, pairs, {
        "visibles": len(indices), "coincidencias": len(pairs),
        "repetibilidad": len(pairs)/len(indices) if len(indices) else None,
        "error_medio_px": float(np.mean(errors)) if errors else None,
        "transformacion": transform.tolist(), "tolerancia_px": 3,
        "nota": "Control sintético; correspondencias evaluadas con transformación conocida, no registro clínico estimado."}


def prepare(image, mask, max_side):
    """ROI anotada + contexto, con transformación de coordenadas explícita."""
    if mask.shape != image.shape or not mask.any():
        raise ValueError("ROI vacía o de dimensiones distintas a la imagen")
    yy, xx = np.nonzero(mask)
    padding = max(100, int(max(np.ptp(xx)+1, np.ptp(yy)+1)*0.6))
    x0, y0 = max(0, int(xx.min())-padding), max(0, int(yy.min())-padding)
    x1, y1 = min(image.shape[1], int(xx.max())+1+padding), min(image.shape[0], int(yy.max())+1+padding)
    crop = image[y0:y1, x0:x1]
    factor = min(1, max_side/max(crop.shape))
    width, height = max(1, round(crop.shape[1]*factor)), max(1, round(crop.shape[0]*factor))
    small = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    roi = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    return small, roi, {"recorte_original_xyxy": [x0, y0, x1, y1], "escala_x": width/crop.shape[1], "escala_y": height/crop.shape[0], "forma_original": list(image.shape)}


def draw(ax, image, title, roi=None, peaks=()):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    if roi is not None and roi.any() and not roi.all():
        ax.contour(roi, levels=[0.5], colors=["#00d6d6"], linewidths=0.8)
    for x, y, r, votes in peaks:
        ax.add_patch(Circle((x, y), r, fill=False, color="#ffbd59", lw=0.9))
    ax.set_title(title, fontsize=10); ax.axis("off")


def save_figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def analyze(path, mask_path, out, args):
    out.mkdir(parents=True, exist_ok=True)
    image = read_gray(path)
    mask = read_gray(mask_path) > 0
    crop, roi, coordinates = prepare(image, mask, args.max_side)
    clahe = cv2.createCLAHE(clipLimit=args.clip, tileGridSize=(8, 8)).apply(crop)
    allowed = crop > 5  # idéntica máscara para ambas ramas, no se restringe a la anotación.
    rows, results = [], {}
    selected_threshold = args.votes[len(args.votes)//2]
    for name, img in (("sin_CLAHE", crop), ("con_CLAHE", clahe)):
        edges, acc = gradient_hough(img, args.radii, args.canny[0], args.canny[1])
        for threshold in args.votes:
            peaks = find_peaks(acc, args.radii, threshold, allowed)
            rows.append({"caso": path.stem, "rama": name, "umbral": threshold,
                         "picos": len(peaks), "centros_en_roi": sum(int(roi[y, x]) for x, y, _, _ in peaks),
                         "nitidez": peak_quality(acc, peaks, args.radii), "pico_maximo": int(acc.max()),
                         "pixeles_borde": int(np.count_nonzero(edges))})
        peaks = find_peaks(acc, args.radii, selected_threshold, allowed)
        sweep = np.array([[len(find_peaks(acc[i:i+1], [r], t, allowed)) for i, r in enumerate(args.radii)] for t in args.votes])
        results[name] = dict(edges=edges, acc=acc, peaks=peaks, sweep=sweep)
        np.savez_compressed(out/f"acumulador_{name}.npz", acumulador=acc, radios=args.radii, bordes=edges, roi=roi)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for row, (name, img) in enumerate((("sin_CLAHE", crop), ("con_CLAHE", clahe))):
        res = results[name]
        draw(axes[row, 0], img, "Original" if row == 0 else "CLAHE (8 x 8)", roi)
        draw(axes[row, 1], res["edges"], "Bordes Canny", roi)
        draw(axes[row, 2], crop, f"Hough: {len(res['peaks'])} candidatos", roi, res["peaks"])
    fig.suptitle(f"Cian: ROI anotada | Dorado: círculos | Umbral: {selected_threshold} votos", fontsize=11)
    fig.tight_layout(); save_figure(fig, out/"comparacion.png")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    vmax = max(int(r["acc"].max()) for r in results.values()) or 1
    for col, (name, res) in enumerate(results.items()):
        m = axes[0, col].imshow(res["acc"].max(axis=0), cmap="magma", vmin=0, vmax=vmax)
        axes[0, col].set_title(name.replace("_", " ")); axes[0, col].axis("off")
        fig.colorbar(m, ax=axes[0, col], label="Votos (máximo sobre radios)", shrink=0.8)
        peak_index = np.unravel_index(res["acc"].argmax(), res["acc"].shape)
        ri, y, x = peak_index
        left, right = max(0, x-12), min(crop.shape[1], x+13)
        axes[1, col].plot(np.arange(left, right)-x, res["acc"][ri, y, left:right], "o-", ms=3)
        axes[1, col].set(xlabel="Desplazamiento horizontal (px)", ylabel="Votos", ylim=(0, vmax+1), title=f"Perfil del máximo: r={args.radii[ri]}, centro=({x},{y})")
        axes[1, col].grid(alpha=0.25)
    fig.tight_layout(); save_figure(fig, out/"picos.png")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    draw(axes[0], crop, "Región analizada y ROI", roi)
    max_count = max(int(r["sweep"].max()) for r in results.values()) or 1
    for ax, (name, res) in zip(axes[1:], results.items()):
        m = ax.imshow(res["sweep"], cmap="Blues", aspect="auto", vmin=0, vmax=max_count)
        ax.set_xticks(range(len(args.radii)), args.radii, rotation=45, fontsize=8)
        ax.set_yticks(range(len(args.votes)), args.votes)
        ax.set(xlabel="Radio (px procesados)", ylabel="Umbral de votos", title=name.replace("_", " "))
        for i in range(len(args.votes)):
            for j in range(len(args.radii)):
                ax.text(j, i, str(res["sweep"][i, j]), ha="center", va="center", fontsize=7, color="white" if res["sweep"][i,j] > max_count*0.6 else "black")
    fig.colorbar(m, ax=axes[1:], label="Picos por radio", shrink=0.7)
    save_figure(fig, out/"barrido.png")
    response, points = harris(clahe)
    moved, q, predicted, pairs, repeat = repeatability(clahe, points)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    signed = np.sign(response)*np.log1p(np.abs(response)/1e-9)
    lim = max(float(np.abs(signed).max()), 1)
    m = axes[0].imshow(signed, cmap="coolwarm", vmin=-lim, vmax=lim)
    if len(points): axes[0].scatter(points[:,0], points[:,1], s=12, facecolors="none", edgecolors="black", lw=0.6)
    axes[0].set_title("Harris: signo(R) log(1+|R|/1e-9)", fontsize=9); axes[0].axis("off")
    fig.colorbar(m, ax=axes[0], shrink=0.65)
    draw(axes[1], crop, f"{len(points)} anclas candidatas", roi)
    if len(points): axes[1].scatter(points[:,0], points[:,1], s=12, facecolors="none", edgecolors="#ffbd59", lw=0.7)
    draw(axes[2], moved, f"Control: {len(pairs)}/{repeat['visibles']} repetidas")
    if len(q): axes[2].scatter(q[:,0], q[:,1], s=10, color="#ffbd59")
    if len(pairs):
        matched = predicted[[p[0] for p in pairs]]
        axes[2].scatter(matched[:,0], matched[:,1], s=18, marker="+", color="#00d6d6")
    fig.tight_layout(); save_figure(fig, out/"harris.png")
    fig, ax = plt.subplots(figsize=(5, 5))
    draw(ax, image, path.stem)
    x0,y0,x1,y1 = coordinates["recorte_original_xyxy"]
    ax.add_patch(Rectangle((x0,y0), x1-x0, y1-y0, fill=False, color="#00bcbc", lw=1.3))
    save_figure(fig, out/"ubicacion.png")
    np.savez_compressed(out/"harris.npz", respuesta=response, puntos=points, puntos_transformados=q)
    circles = {}
    for name, res in results.items():
        circles[name] = [{"x": x, "y": y, "radio": r, "votos": v,
                          "x_original": x0+(x+0.5)/coordinates["escala_x"]-0.5,
                          "y_original": y0+(y+0.5)/coordinates["escala_y"]-0.5,
                          "radio_original_x": r/coordinates["escala_x"],
                          "radio_original_y": r/coordinates["escala_y"]} for x,y,r,v in res["peaks"]]
    return {"caso": path.stem, "coordenadas": coordinates, "metricas": rows, "harris": repeat,
            "circulos": circles, "umbral_mostrado": selected_threshold,
            "barrido": {k: v["sweep"].tolist() for k,v in results.items()}}, rows


def number(value, digits=3):
    return "N/D" if value is None else f"{value:.{digits}f}"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--segunda", action="store_true", help="Analiza los PNG aportados con ROI compatibles.")
    p.add_argument("--input", type=Path, help="Carpeta PNG; requiere --rois con máscaras PNG del mismo nombre")
    p.add_argument("--rois", type=Path)
    p.add_argument("--output", type=Path, help="Carpeta de métricas y gráficas")
    p.add_argument("--radii", type=int, nargs="+", default=[4,6,8,12,24,48,64,80,96])
    p.add_argument("--votes", type=int, nargs="+", default=[4,7,10])
    p.add_argument("--canny", type=float, nargs=2, default=[20,50])
    p.add_argument("--clip", type=float, default=2)
    p.add_argument("--max-side", type=int, default=640)
    return p


def main(argv=None):
    p = parser(); args = p.parse_args(argv)
    if bool(args.input) != bool(args.rois): p.error("--input y --rois deben especificarse juntos")
    if len(set(args.radii)) < 3 or min(args.radii) < 2 or max(args.radii) > 200: p.error("Proporciona al menos 3 radios distintos de 2 a 200")
    if len(set(args.votes)) < 3 or min(args.votes) < 1: p.error("Proporciona al menos 3 umbrales positivos distintos")
    if not 128 <= args.max_side <= 1536: p.error("--max-side debe estar entre 128 y 1536")
    if not np.isfinite(args.clip) or not 0 < args.clip <= 20: p.error("--clip debe estar en (0,20]")
    if not all(np.isfinite(args.canny)) or not 0 <= args.canny[0] < args.canny[1]: p.error("Canny requiere 0 <= bajo < alto, valores finitos")
    args.radii = sorted(set(args.radii)); args.votes = sorted(set(args.votes))
    if len(args.radii)*args.max_side**2 > 60_000_000: p.error("Acumulador demasiado grande; reduce radios o --max-side")
    source = args.input or Path(__file__).resolve().parent / "datos"
    masks = args.rois or Path(__file__).resolve().parent / "datos"
    if not source.is_dir() or not masks.is_dir(): p.error("Carpetas de entrada inexistentes")
    default = Path(__file__).resolve().parent / "resultados" / ("segunda" if args.segunda else "primera")
    target = (args.output or default).resolve()
    if args.segunda:
        if args.input or args.rois:
            p.error("--segunda admite --output y parámetros de Hough")
        second_run(args, target)
        return
    for protected in (source.resolve(), masks.resolve()):
        if target == protected or protected in target.parents:
            p.error("Los resultados deben guardarse fuera de las entradas")
    paths = sorted(x for x in source.iterdir() if x.suffix.lower() == ".png" and not x.stem.endswith("_roi"))
    if not paths: p.error("No hay PNG en la carpeta de entrada")
    mask_paths = {path: masks/(path.name if args.rois else path.name.replace("_original", "_roi")) for path in paths}
    for path, mask in mask_paths.items():
        if not mask.is_file(): p.error(f"Falta máscara: {mask.name}")
    generate(paths, mask_paths, target, args)


def generate(paths, mask_paths, output, args):
    output.mkdir(parents=True, exist_ok=True)
    summaries, metrics, hashes = [], [], []
    for path in paths:
        print(f"Analizando {path.name}...", flush=True)
        result, rows = analyze(path, mask_paths[path], output/path.stem, args)
        summaries.append(result); metrics.extend(rows)
        hashes.append({"archivo": path.name, "imagen_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "roi_sha256": hashlib.sha256((mask_paths[path]).read_bytes()).hexdigest()})
    with (output/"metricas.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    with (output/"barrido.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f); writer.writerow(["caso", "rama", "umbral", "radio_px", "picos_radio_aislado"])
        for s in summaries:
            for branch, grid in s["barrido"].items():
                for i,t in enumerate(args.votes):
                    for j,r in enumerate(args.radii): writer.writerow([s["caso"],branch,t,r,grid[i][j]])
    payload = {"parametros": {k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, "versiones": {k: metadata.version(k) for k in ("numpy","scipy","matplotlib")}, "entradas": hashes, "casos": summaries}
    (output/"resumen.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def second_run(args, target):
    import pydicom
    root = Path(__file__).resolve().parent
    input_dir = root.parent / "PNG"
    calc = next(root.parent.glob("Actividad 2*")) / "datos"
    paths, masks = [], {}
    with tempfile.TemporaryDirectory(prefix="hough_segunda_") as temporary:
        work = Path(temporary)
        for i in (1, 2, 3, 5, 7):
            stem = f"mastografia_{i:02}"
            new = input_dir / f"{stem}_original.png"
            if i <= 3:
                old = root / "datos" / new.name
                mask = root / "datos" / f"{stem}_roi.png"
            else:
                old = calc / "originales" / new.name
                rois = [pydicom.dcmread(path).pixel_array > 0
                        for path in sorted((calc / "rois").glob(f"{stem}_roi*.dcm"))]
                merged = np.logical_or.reduce(rois).astype(np.uint8) * 255
                mask = work / f"{stem}_roi.png"
                PILImage.fromarray(merged).save(mask)
            if hashlib.sha256(new.read_bytes()).digest() != hashlib.sha256(old.read_bytes()).digest():
                raise ValueError(f"La máscara existente no se puede asociar a {new.name}")
            paths.append(new)
            masks[new] = mask
        generate(paths, masks, target, args)


if __name__ == "__main__":
    main()
