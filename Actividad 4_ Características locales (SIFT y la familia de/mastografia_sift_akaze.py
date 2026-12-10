"""Actividad 4. SIFT/AKAZE, CLAHE y registro de mastografías.

Ejecutar: python mastografia_sift_akaze.py
Guarda métricas y paneles PNG de cada corrida.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as PILImage, ImageDraw, ImageFont

# Configuración de registro
ROOT = Path(__file__).resolve().parent
SEED = 42
RATIO = .75
RANSAC_PX = 3.0


def read_png(path, maximum=1200):
    """Lectura compatible con rutas Unicode, sin ecualización implícita."""
    a = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError(f'Se requiere PNG monocromático uint8: {path}')
    if min(a.shape) < 64:
        raise ValueError(f'Imagen demasiado pequeña: {path}')
    s = min(1., maximum / max(a.shape))
    return cv2.resize(a, (round(a.shape[1]*s), round(a.shape[0]*s)),
                      interpolation=cv2.INTER_AREA) if s < 1 else a


def tissue_mask(a):
    """Mayor componente >10/255; se rellenan huecos y se erosiona el borde."""
    mask = (a > 10).astype('uint8')*255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros_like(a)
    mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype('uint8')*255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask[:] = 0
    cv2.drawContours(mask, contours, -1, 255, -1)
    return cv2.erode(mask, np.ones((15, 15), np.uint8))


def detect(a, mask, method, enhanced):
    work = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(a) if enhanced else a
    detector = (cv2.SIFT_create(nfeatures=0, contrastThreshold=.04, edgeThreshold=10, sigma=1.6)
                if method == 'SIFT' else cv2.AKAZE_create(threshold=.001))
    keys, desc = detector.detectAndCompute(work, mask)
    return work, keys, desc


def ratio_matches(da, db, method):
    """Lowe en dirección móvil -> fija; luego destino único por distancia."""
    if da is None or db is None or len(da) == 0 or len(db) < 2:
        return [], 0
    norm = cv2.NORM_L2 if method == 'SIFT' else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO*p[1].distance]
    unique, used = [], set()
    for m in sorted(good, key=lambda x: x.distance):
        if m.trainIdx not in used:
            unique.append(m)
            used.add(m.trainIdx)
    return unique, len(good)


def project(points, H):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def coverage(points, mask):
    if len(points) < 3 or not np.count_nonzero(mask):
        return 0.
    return min(100., 100.*cv2.contourArea(cv2.convexHull(np.float32(points))) / np.count_nonzero(mask))


def geometry_ok(H, shape):
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        return False
    h, w = shape
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    denominators = np.c_[corners, np.ones(4)] @ H[2]
    if np.min(denominators)*np.max(denominators) <= 0:
        return False
    q = project(corners, H)
    area = abs(cv2.contourArea(q)) / (h*w)
    return bool(cv2.isContourConvex(q) and .2 < area < 5)


def ncc(a, b, mask):
    x, y = a[mask].astype(float), b[mask].astype(float)
    if len(x) < 100 or x.std() < 1e-8 or y.std() < 1e-8:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def repeatability(km, kf, Htruth, mm, mf, fixed):
    """Repetibilidad de centros, emparejamiento geométrico único <=3 px.

    Es una aproximación explícita: no evalúa solapamiento de regiones de escala.
    Las regiones se fijan sobre la imagen original y son iguales con/sin CLAHE.
    """
    h, w = fixed.shape
    ps = project([k.pt for k in km], Htruth) if km else np.empty((0, 2))
    qs = np.float32([k.pt for k in kf]).reshape(-1, 2)
    valid = cv2.warpPerspective(mm, Htruth, (w, h), flags=cv2.INTER_NEAREST) > 0
    valid &= mf > 0
    bright = fixed >= np.percentile(fixed[mf > 0], 75) if np.any(mf) else valid.copy()
    f = fixed.astype('float32')
    std = np.sqrt(np.maximum(0, cv2.blur(f*f, (15, 15))-cv2.blur(f, (15, 15))**2))
    regions = {'total':valid, 'brillante':valid & bright, 'bajo_contraste':valid & (std < 8)}
    def subset(pts, mask):
        if not len(pts): return pts
        ij = np.rint(pts).astype(int)
        inside = (ij[:, 0]>=0)&(ij[:, 0]<w)&(ij[:, 1]>=0)&(ij[:, 1]<h)
        chosen = np.zeros(len(pts), bool)
        chosen[inside] = mask[ij[inside, 1], ij[inside, 0]]
        return pts[chosen]
    result = {}
    for name, mask in regions.items():
        p, q = subset(ps, mask), subset(qs, mask)
        candidates = []
        for i in range(0, len(p), 256):
            d = np.sum((p[i:i+256, None]-q[None])**2, axis=2)
            ii, jj = np.where(d <= 9)
            candidates.extend((float(d[x,y]), i+int(x), int(y)) for x,y in zip(ii,jj))
        up, uq = set(), set()
        for _, i, j in sorted(candidates):
            if i not in up and j not in uq: up.add(i); uq.add(j)
        den = min(len(p), len(q))
        result[name] = {'movil':len(p), 'fija':len(q), 'repetibles':len(up),
                        'porcentaje':100.*len(up)/den if den else None}
    return result


def analyze(fixed, moving, method, enhanced, model, Htruth=None):
    start = time.perf_counter()
    mf, mm = tissue_mask(fixed), tissue_mask(moving)
    wf, kf, df = detect(fixed, mf, method, enhanced)
    wm, km, dm = detect(moving, mm, method, enhanced)
    matches, raw = ratio_matches(dm, df, method)
    src = np.float32([km[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    dst = np.float32([kf[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    H, inlier = None, np.zeros(len(matches), bool)
    cv2.setRNGSeed(SEED)
    required = 3 if model == 'afin' else 4
    if len(matches) >= required:
        if model == 'afin':
            mat, flags = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                ransacReprojThreshold=RANSAC_PX, maxIters=5000, confidence=.995, refineIters=10)
            if mat is not None: H = np.vstack([mat, [0, 0, 1]])
        else:
            H, flags = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX,
                                        maxIters=5000, confidence=.995)
        if H is not None and not np.isfinite(H).all(): H = None
        if H is not None and flags is not None: inlier = flags.ravel().astype(bool)
    count = int(inlier.sum())
    covf, covm = coverage(dst[inlier], mf), coverage(src[inlier], mm)
    sane = geometry_ok(H, moving.shape)
    accepted = bool(sane and count >= 12 and count/max(1,len(matches)) >= .25 and min(covf,covm) >= 10)
    reproj = float(np.median(np.linalg.norm(project(src[inlier], H)-dst[inlier], axis=1))) if count and H is not None else None
    h, w = fixed.shape
    warped = cv2.warpPerspective(moving, H, (w, h)) if sane else None
    overlap = (cv2.warpPerspective(mm, H, (w,h), flags=cv2.INTER_NEAREST)>0)&(mf>0) if sane else np.zeros_like(mf, bool)
    common_pct = 100*np.count_nonzero(overlap)/max(1,np.count_nonzero(mf))
    score = ncc(fixed, warped, overlap) if sane else None
    # Antes/después sobre exactamente los mismos píxeles válidos en el control.
    before, after = None, None
    if Htruth is not None and sane:
        common = overlap & (mm > 0)
        before, after = ncc(fixed,moving,common), ncc(fixed,warped,common)
    truth_error, correct = None, None
    rep = None
    if Htruth is not None:
        correct = int(np.sum(np.linalg.norm(project(src,Htruth)-dst,axis=1)<=3)) if len(matches) else 0
        rep = repeatability(km,kf,Htruth,mm,mf,fixed)
        if sane:
            yy,xx = np.mgrid[0:moving.shape[0]:20, 0:moving.shape[1]:20]
            grid = np.c_[xx.ravel(), yy.ravel()].astype('float32')
            keep = mm[grid[:,1].astype(int),grid[:,0].astype(int)]>0
            grid = grid[keep]
            expected = project(grid,Htruth)
            keep=(expected[:,0]>=0)&(expected[:,0]<w)&(expected[:,1]>=0)&(expected[:,1]<h)
            grid,expected=grid[keep],expected[keep]
            if len(grid): truth_error=float(np.median(np.linalg.norm(project(grid,H)-expected,axis=1)))
    metrics = dict(metodo=method,clahe=enhanced,modelo=model,kp_fija=len(kf),kp_movil=len(km),
        lowe=raw,matches=len(matches),inliers=count,tasa=100*count/max(1,len(matches)),
        cobertura_fija=covf,cobertura_movil=covm,reproyeccion_px=reproj,aceptado=accepted,
        geometria_valida=sane,solapamiento_pct=common_pct,ncc=score,ncc_antes=before,ncc_despues=after,
        error_real_px=truth_error,matches_correctos=correct,repetibilidad=rep,
        segundos=time.perf_counter()-start,H_movil_a_fija=H.tolist() if H is not None else None)
    return dict(metrics=metrics,fixed=fixed,moving=moving,wf=wf,wm=wm,kf=kf,km=km,
                matches=matches,inlier=inlier,warped=warped,overlap=overlap)


def synthetic(fixed):
    h,w=fixed.shape
    M=cv2.getRotationMatrix2D((w/2,h/2),7.,.97)
    M[:,2]+=[.025*w,-.018*h]
    T=np.vstack([M,[0,0,1]])
    base=cv2.warpPerspective(fixed,T,(w,h))
    valid=cv2.warpPerspective((tissue_mask(fixed)>0).astype('uint8'),T,(w,h),flags=cv2.INTER_NEAREST)>0
    noise=np.random.default_rng(SEED).normal(0,1.,base.shape)
    moving=np.zeros_like(fixed)
    moving[valid]=np.clip(.70*base[valid]+15+noise[valid],0,255).astype('uint8')
    return moving,np.linalg.inv(T)


def panel(arrays, labels, width=450, height=420):
    canvas=PILImage.new('RGB',(width*len(arrays),height+40),'#102331')
    draw=ImageDraw.Draw(canvas)
    try: font=ImageFont.truetype('arial.ttf',17)
    except OSError: font=ImageFont.load_default(size=17)
    for i,(a,label) in enumerate(zip(arrays,labels)):
        draw.text((i*width+12,10),label,font=font,fill='white')
        if a is None:
            draw.text((i*width+20,180),'Sin transformación válida',font=font,fill='#f8c77b')
            continue
        im=PILImage.fromarray(a)
        im.thumbnail((width-12,height-10))
        canvas.paste(im,(i*width+(width-im.width)//2,40+(height-im.height)//2))
    return canvas


def visual(result):
    r=result
    # Se dibujan hasta 160 puntos fuertes y 60 matches; las métricas usan todos.
    kf=sorted(r['kf'],key=lambda k:-k.response)[:160]
    km=sorted(r['km'],key=lambda k:-k.response)[:160]
    a=cv2.drawKeypoints(r['wf'],kf,None,(0,220,255),cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    b=cv2.drawKeypoints(r['wm'],km,None,(0,220,255),cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    keys=panel([cv2.cvtColor(a,cv2.COLOR_BGR2RGB),cv2.cvtColor(b,cv2.COLOR_BGR2RGB)],['Fija: keypoints','Móvil: keypoints'])
    shown=r['matches'][:60]
    allmatch=cv2.drawMatches(r['moving'],r['km'],r['fixed'],r['kf'],shown,None,
                            matchColor=(110,110,240),flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    # Verde: inlier; rojo: descartado por RANSAC.
    if shown:
        allmatch=cv2.drawMatches(r['moving'],r['km'],r['fixed'],r['kf'],shown,allmatch,
            matchColor=(70,220,70),matchesMask=r['inlier'][:60].astype(int).tolist(),
            flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG|cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    blend=None
    if r['warped'] is not None:
        blend=np.dstack([r['fixed'],r['warped'],r['fixed']])
        blend[~r['overlap']]=0
    reg=panel([r['fixed'],r['warped'],blend],['Fija original','Móvil transformada','Superposición válida'],width=300,height=380)
    return keys,PILImage.fromarray(cv2.cvtColor(allmatch,cv2.COLOR_BGR2RGB)),reg


def second_run(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = sorted(args.png.glob("*_original.png"))
    if not paths:
        raise FileNotFoundError(f"Sin PNG en {args.png}")
    methods = [(m, c) for m in ("SIFT", "AKAZE") for c in (False, True)]
    stats = {key: [] for key in methods}
    rows = []
    for path in paths:
        fixed = read_png(path, args.lado)
        moving, truth = synthetic(fixed)
        for method, enhanced in methods:
            result = analyze(fixed, moving, method, enhanced, args.modelo, truth)
            stats[method, enhanced].append(result["metrics"])
            rows.append(dict(caso=path.stem, experimento="control", **result["metrics"]))
            stem = f"{path.stem}_{method}_{'clahe' if enhanced else 'original'}"
            for label, image in zip(("puntos", "matches", "registro"), visual(result)):
                image.save(args.salida / f"{stem}_{label}.png")
    save_metrics(args.salida, rows)
    fig,axes=plt.subplots(2,1,figsize=(11.7,7),sharex=True)
    for m,c in methods:
        values=stats[m,c]
        name=m + (" + CLAHE" if c else " / original")
        axes[0].plot(range(1,len(paths)+1),[v["tasa"] for v in values],"o-",label=name)
        axes[1].plot(range(1,len(paths)+1),[v["error_real_px"] for v in values],"o-",label=name)
    axes[0].set_ylabel("Inliers (%)")
    axes[1].set(xlabel="Mastografía",ylabel="Error de rejilla (px)",xticks=range(1,len(paths)+1))
    for ax in axes: ax.grid(alpha=.25);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(args.salida / "inliers_y_error.png", dpi=150);plt.close(fig)


def save_metrics(output, rows):
    (output / "metricas.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    simple = [{k: v for k, v in row.items() if k not in ("repetibilidad", "H_movil_a_fija")} for row in rows]
    with (output / "metricas.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(simple[0]))
        writer.writeheader()
        writer.writerows(simple)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--segunda',action='store_true',help='Usa los PNG aportados con un control geométrico por imagen.')
    ap.add_argument('--png',type=Path,default=ROOT.parent/'PNG')
    ap.add_argument('--datos',type=Path,default=ROOT/'datos')
    ap.add_argument('--salida',type=Path)
    ap.add_argument('--modelo',choices=['afin','homografia'],default='afin')
    ap.add_argument('--lado',type=int,default=1200)
    args=ap.parse_args()
    args.salida = args.salida or ROOT / "resultados" / ("segunda" if args.segunda else "primera")
    if not 256 <= args.lado <= 2400: ap.error('--lado debe estar entre 256 y 2400')
    cv2.setNumThreads(1); cv2.setRNGSeed(SEED)
    args.salida.mkdir(parents=True, exist_ok=True)
    if args.segunda:
        second_run(args)
        return
    manifest=json.loads((args.datos/'procedencia.json').read_text(encoding='utf-8'))
    cases=[]
    for record in manifest['pairs']:
        for view in ['CC','MLO']:
            v=record['views'][view]
            if hashlib.sha256((args.datos/v['file']).read_bytes()).hexdigest()!=v['sha256']:
                raise ValueError('SHA-256 no coincide: '+v['file'])
        fixed=read_png(args.datos/record['views']['CC']['file'],args.lado)
        moving=read_png(args.datos/record['views']['MLO']['file'],args.lado)
        fake,Htruth=synthetic(fixed)
        case={'record':record,'label':record['id'].replace('Calc-Training_',''),'real':[],'control':[]}
        for method in ['SIFT','AKAZE']:
            for enhanced in [False,True]:
                print(f'{case["label"]}: {method}, CLAHE={enhanced}',flush=True)
                case['real'].append(analyze(fixed,moving,method,enhanced,args.modelo))
                case['control'].append(analyze(fixed,fake,method,enhanced,args.modelo,Htruth))
        cases.append(case)
    rows = []
    for case in cases:
        for kind in ("real", "control"):
            for i, result in enumerate(case[kind]):
                rows.append(dict(caso=case["label"], experimento=kind, **result["metrics"]))
                for label, image in zip(("puntos", "matches", "registro"), visual(result)):
                    image.save(args.salida / f"{case['label']}_{kind}_{i}_{label}.png")
    save_metrics(args.salida, rows)


if __name__=='__main__':
    main()
