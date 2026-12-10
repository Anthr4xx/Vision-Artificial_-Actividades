"""Requiere numpy, scipy, pillow, pydicom y matplotlib."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import pydicom


def read_image(path):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError(f"{path}: se requieren PNG monocromáticos de 8 bits; no se convierte silenciosamente")
    return a.astype(np.float32) / 255.0


def read_mask(paths, shape):
    union = np.zeros(shape, dtype=bool)
    ids = []
    for path in paths:
        ds = pydicom.dcmread(path)
        identity = str(ds.get('PatientID', ''))
        if not identity.startswith('Calc-'):
            raise ValueError(f"{path}: el identificador no confirma caso Calc")
        a = ds.pixel_array
        if a.shape != shape:
            raise ValueError(f"{path}: ROI {a.shape} frente a imagen {shape}. No se redimensiona una anotación sin registro espacial.")
        values = np.unique(a)
        if len(values) != 2 or values[0] != 0:
            raise ValueError(f"{path}: no parece una máscara binaria con fondo cero")
        union |= a > 0
        ids.append(identity)
    if not union.any() or union.all():
        raise ValueError('ROI vacía o inválida')
    return union, ids


def crop_with_context(image, mask, margin=64):
    y, x = np.nonzero(mask)
    y0, y1 = max(0, y.min()-margin), min(image.shape[0], y.max()+margin+1)
    x0, x1 = max(0, x.min()-margin), min(image.shape[1], x.max()+margin+1)
    return image[y0:y1,x0:x1], mask[y0:y1,x0:x1], (int(x0),int(y0),int(x1),int(y1))


def operators(a, sigma):
    gx, gy = ndi.sobel(a, axis=1, mode='reflect')/8, ndi.sobel(a, axis=0, mode='reflect')/8
    lap = ndi.laplace(a, mode='reflect')
    # Normalización de escala: permite comparar sigma sin favorecer al menor.
    log = sigma**2 * ndi.gaussian_laplace(a, sigma=sigma, mode='reflect', truncate=4)
    return np.hypot(gx, gy), lap, log


def zero_crossings(a, threshold):
    edges = np.zeros(a.shape, bool)
    for axis in (0,1):
        lo, hi = [slice(None)]*2, [slice(None)]*2
        lo[axis], hi[axis] = slice(None,-1), slice(1,None)
        u,v = a[tuple(lo)],a[tuple(hi)]
        cross = (u*v < 0) & (np.abs(u-v) > threshold)
        edges[tuple(lo)] |= cross
        edges[tuple(hi)] |= cross
    return edges


def metric_regions(a, roi):
    # Selección fija en el original, nunca en la respuesta LoG optimizada.
    highpass = a - ndi.gaussian_filter(a, 3.0)
    threshold = np.percentile(highpass[roi], 90)
    candidates = roi & (highpass >= threshold) & (highpass > 0)
    background = ndi.binary_dilation(roi, iterations=24) & ~ndi.binary_dilation(roi, iterations=4) & (a > 0.05)
    if candidates.sum() < 5 or background.sum() < 30:
        raise ValueError('Pocos píxeles para estimar contraste: revisar ROI y fondo')
    return candidates, background


def cnr(a, signal, background):
    noise = float(np.std(a[background]))
    if noise < 1e-8:
        raise ValueError('Fondo sin variación: CNR indefinida')
    return float(abs(np.mean(a[signal])-np.mean(a[background]))/noise)


def evaluate(a, roi, sigmas, alpha=1.0):
    signal, bg = metric_regions(a, roi)
    original_cnr = cnr(a, signal, bg)
    rows, responses = [], []
    for sigma in sigmas:
        _, _, response = operators(a, sigma)
        enhanced = a - alpha * response  # sin recorte ni normalización para medir
        after = cnr(enhanced, signal, bg)
        drift = float(np.sqrt(np.mean((enhanced[bg]-a[bg])**2)))
        texture = float(np.std(a[bg]))
        score = after / (1 + drift / max(texture, 1e-8))
        rows.append(dict(sigma=float(sigma),cnr_antes=original_cnr,cnr_despues=after,
                         cambio_rms_fondo=drift,score=score,
                         fraccion_fuera_rango=float(np.mean((enhanced<0)|(enhanced>1)))))
        responses.append(response)
    best = int(np.argmax([row['score'] for row in rows]))
    return rows, responses, best, signal, bg

ROOT = Path(__file__).resolve().parent
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def panel(ax, a, title, signed=False, limit=None):
    if signed:
        limit = limit or max(float(np.percentile(np.abs(a),99.5)),1e-6)
        ax.imshow(a,cmap='coolwarm',vmin=-limit,vmax=limit)
    else:
        ax.imshow(a,cmap='gray',vmin=0,vmax=limit or 1)
    ax.set_title(title,fontsize=10)
    ax.axis('off')


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path,dpi=170,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description='Sobel, Laplaciano y LoG; rutas relativas al directorio actual.')
    p.add_argument('--input',type=Path,default=ROOT/'datos/originales')
    p.add_argument('--rois',type=Path,default=ROOT/'datos/rois')
    p.add_argument('--output',type=Path)
    p.add_argument('--segunda', action='store_true', help='Usa DICOM nativo con las ROI verificadas.')
    p.add_argument('--dicom', type=Path, default=ROOT.parent/'DICOM')
    p.add_argument('--sigmas',type=float,nargs='+',default=[0.8,1.2,2.0,3.0])
    p.add_argument('--alpha',type=float,default=1.0)
    args=p.parse_args()
    args.output = args.output or ROOT / "resultados" / ("segunda" if args.segunda else "primera")
    args.sigmas=sorted(set(args.sigmas))
    if len(args.sigmas)<3 or any(not np.isfinite(s) or s<0.6 or s>10 for s in args.sigmas):
        p.error('Indica al menos tres sigmas distintos y finitos entre 0.6 y 10 píxeles.')
    if not np.isfinite(args.alpha) or not 0<args.alpha<=5:
        p.error('alpha debe estar entre 0 y 5, excluyendo cero')

    args.output.mkdir(parents=True, exist_ok=True)
    analyze(args, args.output)


def analyze(args, figures):
    images = (sorted(path for path in args.dicom.glob("*.dcm")
                     if any(args.rois.glob(f"{path.stem}_roi*_original.dcm")))
              if args.segunda else sorted(args.input.glob('*_original.png')))
    if not images:
        raise FileNotFoundError("No hay imágenes de entrada con ROI para procesar.")
    summaries=[]
    allrows=[]
    for path in images:
        name=path.stem.removesuffix('_original')
        print(f'Analizando {name}',flush=True)
        if args.segunda:
            dicom = pydicom.dcmread(path)
            raw = dicom.pixel_array
            original = raw.astype(np.float32) / (2 ** int(dicom.BitsStored) - 1)
            if dicom.PhotometricInterpretation == "MONOCHROME1":
                original = 1 - original
        else:
            original=read_image(path)
        paths=sorted(args.rois.glob(f'{name}_roi*_original.dcm'))
        if not paths:
            raise ValueError(f'{name}: faltan máscaras DICOM')
        mask,ids=read_mask(paths,original.shape)
        if args.segunda and any(identity.rsplit("_", 1)[0] != dicom.PatientID for identity in ids):
            raise ValueError(f"{name}: identificadores de la mamografía y su ROI incompatibles")
        # El contexto supera el soporte de los kernels; no se reduce resolución.
        a,roi,box=crop_with_context(original,mask,margin=max(64,int(np.ceil(4*max(args.sigmas)))+24))
        rows,logs,best,signal,bg=evaluate(a,roi,args.sigmas,args.alpha)
        sigma=args.sigmas[best]
        sobel,lap,_=operators(a,sigma)
        selected=logs[best]
        folder=figures/name
        folder.mkdir(exist_ok=True)
        fig,ax=plt.subplots(figsize=(6,8))
        panel(ax,original,'Localización de ROI (rojo) y recorte (amarillo)')
        ax.contour(mask,levels=[0.5],colors='red',linewidths=0.5)
        x0,y0,x1,y1=box
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='yellow',linewidth=1))
        save(fig,folder/'localizacion.png')
        fig,axes=plt.subplots(1,4,figsize=(16,5))
        panel(axes[0],a,'Original, resolución nativa')
        panel(axes[1],sobel,'Magnitud Sobel',limit=max(float(np.percentile(sobel,99.5)),1e-6))
        panel(axes[2],lap,'Laplaciano directo (con signo)',True)
        panel(axes[3],selected,f'LoG normalizado, σ={sigma:g} px',True)
        fig.suptitle('Escalas de contraste independientes por operador: comparar estructura, no brillo')
        save(fig,folder/'comparacion.png')
        limit=max(float(np.percentile(np.abs(np.stack(logs)),99.5)),1e-6)
        fig,axes=plt.subplots(2,len(logs),figsize=(4*len(logs),8),squeeze=False)
        for j,(s,log,row) in enumerate(zip(args.sigmas,logs,rows)):
            panel(axes[0,j],log,f'σ={s:g} px; escala común',True,limit)
            axes[0,j].contour(roi,levels=[0.5],colors='yellow',linewidths=0.5)
            panel(axes[1,j],a-args.alpha*log,f'Realce: CNR={row["cnr_despues"]:.3f}')
            axes[1,j].contour(roi,levels=[0.5],colors='red',linewidths=0.5)
        save(fig,folder/'barrido_sigma.png')
        fig,axes=plt.subplots(1,3,figsize=(12,5))
        panel(axes[0],a,'Original y regiones de medición')
        axes[0].contour(signal,levels=[0.5],colors='lime',linewidths=0.4)
        axes[0].contour(bg,levels=[0.5],colors='cyan',linewidths=0.4)
        # Umbrales relativos a variación del fondo: evidencia descriptiva, no falsos positivos clínicos.
        for ax,response,title in [(axes[1],lap,'Laplaciano'),(axes[2],selected,'LoG')]:
            threshold=2*float(np.std(response[bg]))
            edges=zero_crossings(response,threshold)
            panel(ax,edges,f'{title}: cruces por cero\nUmbral=2·DE(fondo)')
        save(fig,folder/'cruces_y_regiones.png')
        np.savez_compressed(folder/'respuestas.npz',original=a,roi=roi,signal=signal,background=bg,
                            sobel=sobel,laplaciano=lap,log=np.stack(logs),sigmas=args.sigmas,
                            realce=a-args.alpha*selected)
        for row in rows:
            allrows.append(dict(imagen=name,**row))
        summaries.append(dict(imagen=name,identificadores=ids,recorte_xyxy=box,
                              sigma_elegido=sigma,seleccion='Provisional: revisar visualmente',
                              metricas=rows,senial_pixeles=int(signal.sum()),fondo_pixeles=int(bg.sum())))
    with (figures / "metricas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    (figures / "resumen.json").write_text(
        json.dumps(dict(sigmas=args.sigmas, alpha=args.alpha, casos=summaries), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
