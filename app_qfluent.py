#!/usr/bin/env python3
"""
Lung Volume Change Heatmap Viewer — Professional Edition
Shima et al. (2023) Thorax 78(4):344-353 Supplementary Implementation
developed by christ.paul90@gmail.com
"""

import os, sys, glob
import numpy as np
import SimpleITK as sitk
import pydicom

from PySide6.QtWidgets import (
    QApplication, QVBoxLayout, QHBoxLayout, QFileDialog, QSizePolicy,
    QLabel, QWidget, QFrame, QMessageBox, QSplitter, QSlider as QSliderRaw,
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap, QImage, QIcon, QFont, QColor, QPalette

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

# ═══════════ Theme (pure QSS, no external library) ═══════════
BG0       = "#101010"   # root background
BG1       = "#181818"   # cards
BG2       = "#202020"   # inputs
BORDER    = "#2c2c2c"
ACCENT    = "#2196F3"
ACCENT_H  = "#42A5F5"
TEXT1     = "#e0e0e0"
TEXT2     = "#b8b8b8"
TEXT3     = "#888888"
STAT_RED  = "#ff6b6b"
STAT_GRN  = "#69f0ae"

def apply_palette(app):
    p = QPalette()
    p.setColor(QPalette.ColorRole.Window, QColor(BG0))
    p.setColor(QPalette.ColorRole.WindowText, QColor(TEXT1))
    p.setColor(QPalette.ColorRole.Base, QColor(BG1))
    p.setColor(QPalette.ColorRole.Text, QColor(TEXT1))
    p.setColor(QPalette.ColorRole.Button, QColor(BG2))
    p.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT1))
    p.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor("#fff"))
    p.setColor(QPalette.ColorRole.PlaceholderText, QColor("#707070"))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor(BG1))
    p.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT1))
    app.setPalette(p)

FONT_SM   = QFont("Segoe UI", 10)
FONT_BD   = QFont("Segoe UI", 11)
FONT_LB   = QFont("Segoe UI", 10, QFont.Weight.Bold)
FONT_TL   = QFont("Segoe UI", 14, QFont.Weight.Bold)
FONT_MN   = QFont("Consolas", 11)

# ═══════════ Reusable widget factories ═══════════

def _ql(text, font=None, color=None, align=None, p=None, sel=False):
    w = QLabel(text, p)
    if font: w.setFont(font)
    if color: w.setStyleSheet(f"color: {color}; background: transparent;")
    if align: w.setAlignment(align)
    if sel: w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return w

def title_lbl(text, p=None):  return _ql(text, FONT_TL, TEXT1, p=p)
def section_lbl(text, p=None): return _ql(text, FONT_LB, TEXT2, p=p)
def body_lbl(text, p=None):   return _ql(text, FONT_BD, TEXT1, p=p)
def dim_lbl(text, p=None):    return _ql(text, FONT_BD, TEXT3, p=p)
def stat_lbl(text, p=None):   return _ql(text, FONT_MN, STAT_RED, sel=True, p=p)

def card(p=None):
    w = QFrame(p)
    w.setStyleSheet(f"background-color: {BG1}; border: 1px solid {BORDER}; border-radius: 6px;")
    return w

def btn(text, p=None, accent=False):
    w = QFrame(p); w.setCursor(Qt.CursorShape.PointingHandCursor)
    bg = ACCENT if accent else BG2; hv = ACCENT_H if accent else "#2c2c2c"
    w.setStyleSheet(f"""
        QFrame {{ background-color: {bg}; border: 1px solid {BORDER};
                  border-radius: 4px; }}
        QFrame:hover {{ background-color: {hv}; }}
    """)
    l = QLabel(text, w); l.setFont(FONT_BD)
    l.setStyleSheet(f"color: {'#fff' if accent else TEXT1}; background: transparent;")
    l.setAlignment(Qt.AlignmentFlag.AlignCenter)
    ly = QHBoxLayout(w); ly.setContentsMargins(6, 4, 6, 4); ly.addWidget(l)
    w._label = l; return w

def click(widget, fn):
    def handler(e):
        if e.button() == Qt.MouseButton.LeftButton: fn()
        e.accept()
    widget.mousePressEvent = handler

def edit_box(ph, p=None):
    w = QFrame(p)
    w.setStyleSheet(f"""
        QFrame {{ background-color: {BG2}; border: 1px solid {BORDER}; border-radius: 4px; }}
    """)
    l = QHBoxLayout(w); l.setContentsMargins(10, 5, 10, 5)
    t = QLabel(ph, w); t.setFont(FONT_BD)
    t.setStyleSheet(f"color: {TEXT3}; background: transparent; border: none;")
    t.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByKeyboard)
    l.addWidget(t); w._txt = t; w._ph = ph
    return w

def set_edit(w, val):
    w._txt.setText(val if val else w._ph)
    w._txt.setStyleSheet(f"color: {TEXT1 if val else TEXT3}; background: transparent; border: none;")

def get_edit(w):
    t = w._txt.text(); return t if t != w._ph else ""

def cslider(mn, mx, dv, p=None):
    s = QSliderRaw(Qt.Orientation.Horizontal, p)
    s.setRange(mn, mx); s.setValue(dv); s.setFixedWidth(120)
    s.setStyleSheet(f"""
        QSlider::groove:horizontal {{ background: #252525; height: 5px; border-radius: 2px; }}
        QSlider::handle:horizontal {{ background: {ACCENT}; width: 13px; height: 13px;
            margin: -4px 0; border-radius: 7px; }}
        QSlider::handle:horizontal:hover {{ background: {ACCENT_H}; }}
        QSlider::sub-page:horizontal {{ background: #16457a; border-radius: 2px; }}
    """)
    return s

# ═══════════ Mesh Presets ═══════════
TARGET_SPACINGS = [(80, 120), (50, 75), (35, 55), (24, 36), (18, 27)]

def build_mesh_presets(sx, sy, sz, spx, spy, spz):
    d = {}
    for lv, (txy, tz) in enumerate(TARGET_SPACINGS, 1):
        d[lv] = [max(2, int(np.ceil(sx*spx/txy))), max(2, int(np.ceil(sy*spy/txy))),
                  max(2, int(np.ceil(sz*spz/tz)))]
    return d

# ═══════════ Computation ═══════════

def load_ct_series(d):
    r = sitk.ImageSeriesReader(); ids = r.GetGDCMSeriesIDs(d)
    if not ids: raise ValueError(f"No DICOM in: {d}")
    r.SetFileNames(r.GetGDCMSeriesFileNames(d, ids[0])); return r.Execute()

def segment_lungs(img, lo=-1000, hi=-400):
    b = sitk.BinaryThreshold(img, lo, hi, 1, 0)
    b = sitk.BinaryMorphologicalOpening(b, [2,2,2]); b = sitk.BinaryFillhole(b)
    c = sitk.ConnectedComponent(b); r = sitk.RelabelComponent(c, 1000)
    return sitk.BinaryThreshold(r, 1, 2, 1, 0)

def register_images(fixed, moving, mesh=(8,8,4), mask=None):
    f = sitk.Cast(fixed, sitk.sitkFloat32); m = sitk.Cast(moving, sitk.sitkFloat32)
    mk = sitk.Cast(mask, sitk.sitkUInt8) if mask is not None else None
    r = sitk.ImageRegistrationMethod(); r.SetMetricAsMeanSquares()
    r.SetOptimizerAsLBFGSB(1e-5, 100, maximumNumberOfCorrections=5,
        maximumNumberOfFunctionEvaluations=1000, costFunctionConvergenceFactor=1e+7)
    r.SetShrinkFactorsPerLevel([4,2]); r.SetSmoothingSigmasPerLevel([2.0,1.0])
    r.SetSmoothingSigmasAreSpecifiedInPhysicalUnits(True)
    r.SetInitialTransform(sitk.BSplineTransformInitializer(f, mesh), inPlace=False)
    if mk: r.SetMetricFixedMask(mk)
    r.SetInterpolator(sitk.sitkLinear); return r.Execute(f, m)

def compute_vc(fixed, tx):
    df = sitk.TransformToDisplacementField(tx, sitk.sitkVectorFloat64,
        fixed.GetSize(), fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection())
    return sitk.DisplacementFieldJacobianDeterminant(sitk.Cast(df, sitk.sitkVectorFloat32), True) * 100.0

def slice2rgba(s, m, vmin, vmax, cm='RdBu_r'):
    mp = plt.get_cmap(cm); v = m > 0
    n = np.clip((s-vmin)/(vmax-vmin+1e-10), 0, 1); r = mp(n); r[~v] = [0,0,0,0]
    return (r*255).astype(np.uint8)

def rgba2qimg(r): h, w, _ = r.shape; return QImage(r.data.tobytes(), w, h, w*4, QImage.Format_RGBA8888)

def overlay(ct, h, m, vmin, vmax, wl=-600, ww=1500):
    cm = plt.get_cmap('RdBu_r')
    ctc = np.clip((ct.astype(np.float32)-(wl-ww/2))/ww,0,1)
    ctg = (ctc*255).astype(np.uint8); v = m > 0
    cl = cm(np.clip((h-vmin)/(vmax-vmin+1e-10),0,1)); cl = (cl*255).astype(np.uint8)
    a = (0.65*v.astype(np.float32))[:,:,None]
    ct4 = np.dstack([ctg,ctg,ctg,np.full_like(ctg,255)])
    rs = ((1-a)*ct4 + a*cl).astype(np.uint8); rs[:,:,3] = 255
    return rs

def dcm_meta(d):
    fs = sorted(glob.glob(os.path.join(d,'*.dcm'))) or \
         sorted([os.path.join(d,f) for f in os.listdir(d) if os.path.isfile(os.path.join(d,f))])
    ds = pydicom.dcmread(fs[0], force=True)
    pid = str(getattr(ds,'PatientID','UNKNOWN')).strip()
    thk = str(getattr(ds,'SliceThickness','0'))
    ins = set()
    for f in fs[:2000]:
        try:
            x = pydicom.dcmread(f, force=True, stop_before_pixels=True)
            v = getattr(x, 'InstanceNumber', None)
            if v is not None: ins.add(int(v))
        except: pass
    return {'patient_id': pid, 'slice_thickness': thk,
            'num_slices': len(ins) if ins else len(fs), 'file_count': len(fs)}

# ═══════════ Worker ═══════════

class ComputeWorker(QThread):
    progress = Signal(str); finished = Signal(dict); error = Signal(str)

    def __init__(self, i, e, mesh=(8,8,4)):
        super().__init__(); self.i = i; self.e = e; self.m = mesh

    def run(self):
        try:
            self.progress.emit("加载吸气相 ..."); ins = load_ct_series(self.i)
            self.progress.emit("加载呼气相 ..."); ex = load_ct_series(self.e)
            self.progress.emit("分割肺实质 ..."); mk = segment_lungs(ins)
            self.progress.emit("配准中 ...")
            il = sitk.Multiply(sitk.Cast(ins,sitk.sitkFloat32), sitk.Cast(mk,sitk.sitkFloat32))
            el = sitk.Multiply(sitk.Cast(ex,sitk.sitkFloat32), sitk.Cast(mk,sitk.sitkFloat32))
            tx = register_images(il, el, mesh=self.m, mask=mk)
            self.progress.emit("Jx100 ...")
            vc = sitk.Mask(compute_vc(il, tx), mk, outsideValue=0.0, maskingValue=0.0)
            va = sitk.GetArrayFromImage(vc); ma = sitk.GetArrayFromImage(mk)
            vv = ma > 0; vox = float(np.prod(ins.GetSpacing())); lv = int(ma.sum())
            lvm = lv*vox/1000.0
            self.progress.emit("Mismatch ...")
            ew = sitk.Resample(sitk.Cast(ex,sitk.sitkFloat32), ins, tx, sitk.sitkLinear, -1024.0)
            ea = sitk.GetArrayFromImage(ew); ia = sitk.GetArrayFromImage(ins)
            mm_mask = (ia>-950)&(ea<-856)&(ma.astype(bool))
            tr_mask = (ea>=-950)&(ea<=-856)&(ma.astype(bool))
            mm = int(mm_mask.sum())*vox/1000.0
            tr = int(tr_mask.sum())*vox/1000.0
            mm_hu = f"insp {ia[mm_mask].min():.0f}~{ia[mm_mask].max():.0f} HU | exp {ea[mm_mask].min():.0f}~{ea[mm_mask].max():.0f} HU" if mm_mask.any() else "无"
            tr_hu = f"{ea[tr_mask].min():.0f}~{ea[tr_mask].max():.0f} HU" if tr_mask.any() else "无"
            v = va[vv]
            self.progress.emit("完成")
            self.finished.emit({
                'vol_arr': va, 'mask_arr': ma, 'ct_arr': sitk.GetArrayFromImage(ins),
                'spacing': tuple(float(s) for s in ins.GetSpacing()),
                'vmin': float(np.percentile(v,1)), 'vmax': float(np.percentile(v,99)),
                'lung_vol_ml': lvm, 'mesh': self.m,
                'mean_vc': float(np.mean(v)), 'std_vc': float(np.std(v)),
                'p5': float(np.percentile(v,5)), 'p95': float(np.percentile(v,95)),
                'low': float(np.sum(v<95)/len(v)*100), 'high': float(np.sum(v>105)/len(v)*100),
                'mismatch_ml': mm, 'trap_ml': tr,
                'mm_hu': mm_hu, 'tr_hu': tr_hu,
            })
        except Exception as ex:
            self.error.emit(str(ex))

# ═══════════ Viewer ═══════════

class SliceViewer(QWidget):
    AN = {'axial':'轴位','coronal':'冠状','sagittal':'矢状'}

    def __init__(self):
        super().__init__(); self.data = None; self.ax = 'coronal'; self.ov = False
        l = QVBoxLayout(self); l.setContentsMargins(0,0,0,0); l.setSpacing(0)
        self.img = QLabel(); self.img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img.setStyleSheet("background-color: #060606; border-radius: 6px;")
        self.inf = dim_lbl("就绪"); self.inf.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sld = cslider(0,1,0); self.sld.setEnabled(False)
        self.sld.valueChanged.connect(self._r)
        l.addWidget(self.img, 1); l.addWidget(self.inf); l.addWidget(self.sld)

    def set_data(self, d):
        self.data = d; self.sld.setEnabled(True); self._u(); self._r()

    def toggle(self, v): self.ov = v; self._r()

    def _u(self):
        n = self.data['vol_arr'].shape[{'axial':0,'coronal':1,'sagittal':2}[self.ax]]
        self.sld.setRange(0, n-1); self.sld.setValue(n//2)

    def switch(self, ax): self.ax = ax; self._u(); self._r()

    def _r(self, *_):
        if self.data is None: return
        i = self.sld.value(); va, ma, ct = self.data['vol_arr'], self.data['mask_arr'], self.data['ct_arr']
        sx, sy, sz = self.data['spacing']; vm, vx = self.data['vmin'], self.data['vmax']
        if self.ax == 'axial':
            s=va[i,:,:]; m=ma[i,:,:]; c=ct[i,:,:]; hs,ws=sy,sx; n=va.shape[0]
        elif self.ax == 'coronal':
            s=np.flipud(va[:,i,:]); m=np.flipud(ma[:,i,:]); c=np.flipud(ct[:,i,:]); hs,ws=sz,sx; n=va.shape[1]
        else:
            s=np.flipud(va[:,:,i]); m=np.flipud(ma[:,:,i]); c=np.flipud(ct[:,:,i]); hs,ws=sz,sy; n=va.shape[2]
        self.inf.setText(f"{self.AN[self.ax]}  第 {i+1}/{n} 层")
        r = overlay(c,s,m,vm,vx) if self.ov else slice2rgba(s,m,vm,vx)
        ph,pw=r.shape[:2]; a=(ph*hs)/(pw*ws+1e-10)
        lw=self.img.width() or 600; lh=self.img.height() or 420
        dw,dh = (int(lh*a),lh) if lw/lh > a else (lw,int(lw/a))
        pm = QPixmap.fromImage(rgba2qimg(r)).scaled(
            max(dw,1), max(dh,1), Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.img.setPixmap(pm)

# ═══════════ Main Window ═══════════
LOGO = os.path.join(getattr(sys,'_MEIPASS',os.path.dirname(__file__)), 'logo.png')

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CT 肺容积变化热力图")
        self.resize(1240, 860); self.setMinimumSize(960, 640)
        if os.path.exists(LOGO): self.setWindowIcon(QIcon(LOGO))
        self.mesh_presets = build_mesh_presets(512,512,46,0.574,0.574,5.0)

        root = QVBoxLayout(self); root.setSpacing(0); root.setContentsMargins(0,0,0,0)

        # ── Title bar ──
        tb = QFrame(self)
        tb.setStyleSheet(f"background-color: #141414; border-bottom: 1px solid {BORDER};")
        tb.setFixedHeight(38)
        bl = QHBoxLayout(tb); bl.setContentsMargins(16,0,16,0); bl.setSpacing(12)
        bl.addWidget(title_lbl("CT 肺容积变化热力图"))
        bl.addWidget(dim_lbl("V(%) = J x 100   |   100 = 无变化   |   < 100 收缩   |   > 100 膨胀"))
        bl.addStretch()
        c = QLabel("developed by christ.paul90@gmail.com"); c.setFont(FONT_SM)
        c.setStyleSheet(f"color: {TEXT3};"); bl.addWidget(c)
        root.addWidget(tb)

        # ── Splitter ──
        sp = QSplitter(Qt.Orientation.Horizontal, self); sp.setHandleWidth(1)
        sp.setStyleSheet(f"QSplitter::handle {{ background-color: {BORDER}; }}")

        # ═══ Left Panel ═══
        left = QWidget(self); left.setStyleSheet(f"background-color: {BG0};")
        ll = QVBoxLayout(left); ll.setSpacing(14); ll.setContentsMargins(16,14,16,14)
        left.setFixedWidth(400)

        # Input section
        ll.addWidget(section_lbl("数据输入"))
        c1 = card(); c1l = QVBoxLayout(c1); c1l.setSpacing(10); c1l.setContentsMargins(14,12,14,12)

        c1l.addWidget(body_lbl("吸气相 CT"))
        self.ie = edit_box("选择 DICOM 目录 ...")
        self.ie._tooltip = "选择吸气相 DICOM 目录"
        self.ie._txt.setToolTip(self.ie._tooltip)
        ib = btn("浏览"); click(ib, lambda: self._browse(self.ie))
        r1 = QHBoxLayout(); r1.setSpacing(8); r1.addWidget(self.ie,1); r1.addWidget(ib); c1l.addLayout(r1)

        c1l.addWidget(body_lbl("呼气相 CT"))
        self.ee = edit_box("选择 DICOM 目录 ...")
        self.ee._tooltip = "选择呼气相 DICOM 目录"
        self.ee._txt.setToolTip(self.ee._tooltip)
        eb = btn("浏览"); click(eb, lambda: self._browse(self.ee))
        r2 = QHBoxLayout(); r2.setSpacing(8); r2.addWidget(self.ee,1); r2.addWidget(eb); c1l.addLayout(r2)

        self.cb = btn("开始计算", accent=True); self.cb.setFixedHeight(38)
        click(self.cb, self._start)
        c1l.addWidget(self.cb); ll.addWidget(c1)

        # Registration section
        ll.addWidget(section_lbl("配准参数"))
        c2 = card(); c2l = QVBoxLayout(c2); c2l.setSpacing(8); c2l.setContentsMargins(14,12,14,12)
        c2l.addWidget(body_lbl("B-spline 控制网格精度"))
        self.ms = cslider(1,5,3); self.ms.valueChanged.connect(self._mesh)
        rh = QHBoxLayout(); rh.setSpacing(8); rh.addWidget(self.ms)
        self.mv = body_lbl("3  [8x8x4]"); rh.addWidget(self.mv); rh.addStretch(); c2l.addLayout(rh)
        self.mn = dim_lbl("XY≈36.7mm  Z≈57.5mm"); c2l.addWidget(self.mn)
        ll.addWidget(c2)

        # View section
        ll.addWidget(section_lbl("视图控制"))
        c3 = card(); c3l = QVBoxLayout(c3); c3l.setSpacing(8); c3l.setContentsMargins(14,12,14,12)

        self.ab = []
        ar = QHBoxLayout(); ar.setSpacing(4)
        for t,k in [('冠状','coronal'),('矢状','sagittal'),('轴位','axial')]:
            b = btn(t, accent=(k=='coronal')); b.setFixedHeight(30); b._ax = k
            click(b, lambda b=b: self._sw_ax(b._ax)); ar.addWidget(b,1); self.ab.append(b)
        c3l.addLayout(ar)

        orw = QHBoxLayout(); orw.setSpacing(8)
        self.ob = btn("原始图叠加"); self.ob.setFixedHeight(28); self._ov = False
        click(self.ob, self._tgl_ov); orw.addWidget(self.ob, 1)
        xb = btn("导出图片"); xb.setFixedHeight(28); click(xb, self._exp); orw.addWidget(xb, 1)
        c3l.addLayout(orw); ll.addWidget(c3)

        # Stats section
        ll.addWidget(section_lbl("统计参数"))
        self.sc = card(); scl = QVBoxLayout(self.sc); scl.setSpacing(4); scl.setContentsMargins(12,8,12,8)
        self.sw = {}
        for label, key in [
            ("肺容积", "lung"),
            ("均值 ± SD (%)", "msd"),
            ("P5 / P95 (%)", "pp"),
            ("低通气 (<95%)", "low"),
            ("高通气 (>105%)", "high"),
            ("Mismatch (>-950 & <-856)", "mm"),
            ("空气潴留 (-950~-856)", "tp"),
        ]:
            lb = stat_lbl(f"{label}: --"); scl.addWidget(lb); self.sw[key] = lb
        ll.addWidget(self.sc)
        ll.addStretch()

        sp.addWidget(left)

        # ═══ Right Panel (Viewer) ═══
        right = QWidget(self); right.setStyleSheet(f"background-color: {BG0};")
        rl = QVBoxLayout(right); rl.setSpacing(8); rl.setContentsMargins(12,14,12,14)

        # Colorbar gradient with labels
        cb_row = QHBoxLayout(); cb_row.setSpacing(0)
        for v,lbl_t in [("",""),("",""),("100",""),("",""),("","")]:
            la = QLabel(lbl_t); la.setFont(FONT_SM); la.setStyleSheet(f"color: {TEXT3};")
            la.setFixedWidth(55); la.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cb_row.addWidget(la)
        cb_row.addStretch()
        self.cbar = QFrame(); self.cbar.setFixedHeight(16)
        self.cbar.setStyleSheet("""
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #1565C0, stop:0.25 #90CAF9, stop:0.5 #fafafa,
                stop:0.75 #EF9A9A, stop:1 #C62828);
            border-radius: 3px;
        """)
        rl.addLayout(cb_row); rl.addWidget(self.cbar)

        self.viewer = SliceViewer(); rl.addWidget(self.viewer, 1)

        self.sts = dim_lbl("就绪 — 请加载 DICOM 数据"); rl.addWidget(self.sts)

        sp.addWidget(right)
        root.addWidget(sp, 1)

    # ── Slots ──

    def _sw_ax(self, ax):
        for b in self.ab:
            b.setStyleSheet(f"background-color: {'#123a5e' if b._ax==ax else BG2}; "
                            f"border: 1px solid {BORDER}; border-radius: 4px;")
        self.viewer.switch(ax)

    def _tgl_ov(self):
        self._ov = not self._ov
        self.ob.setStyleSheet(f"background-color: {'#123a5e' if self._ov else BG2}; "
                              f"border: 1px solid {BORDER}; border-radius: 4px;")
        self.viewer.toggle(self._ov)

    def _mesh(self, lv):
        m = self.mesh_presets[lv]; nx, ny, nz = m
        sx = getattr(self,'_msx',0.574); sy = getattr(self,'_msy',0.574)
        sz = getattr(self,'_msz',5.0); mx = getattr(self,'_mmx',512); mz = getattr(self,'_mmz',46)
        self.mv.setText(f"{lv}  [{nx}x{ny}x{nz}]")
        self.mn.setText(f"XY≈{mx*sx/nx:.1f}mm  Z≈{mz*sz/nz:.1f}mm")

    def _upm(self):
        try:
            d = get_edit(self.ie)
            if not d or not os.path.isdir(d): return
            meta = dcm_meta(d)
            fs = glob.glob(os.path.join(d,'*.dcm')) or [os.path.join(d,f) for f in os.listdir(d) if os.path.isfile(os.path.join(d,f))]
            ds = pydicom.dcmread(fs[0], force=True)
            rows, cols = int(getattr(ds,'Rows',512)), int(getattr(ds,'Columns',512))
            ps = getattr(ds,'PixelSpacing',[0.574,0.574]); sy,sx = float(ps[0]),float(ps[1])
            sz = float(getattr(ds,'SliceThickness',5.0))
            self._mmx, self._mmz = cols, meta['num_slices']
            self._msx, self._msy, self._msz = sx, sy, sz
            self.mesh_presets = build_mesh_presets(cols, rows, meta['num_slices'], sx, sy, sz)
            self._mesh(self.ms.value())
        except: pass

    def _browse(self, ed):
        d = QFileDialog.getExistingDirectory(self, "择 DICOM 目录")
        if d:
            set_edit(ed, d)
            if ed is self.ie: self._upm()

    def _start(self):
        i = get_edit(self.ie); e = get_edit(self.ee)
        if not i or not e:
            QMessageBox.warning(self, "输入不全", "请选择吸气相和呼气相目录"); return
        if not os.path.isdir(i):
            QMessageBox.warning(self, "路径错误", f"无效目录:\n{i}"); return
        if not os.path.isdir(e):
            QMessageBox.warning(self, "路径错误", f"无效目录:\n{e}"); return

        try: im = dcm_meta(i); em = dcm_meta(e)
        except Exception as ex:
            QMessageBox.critical(self, "DICOM ", str(ex)); return

        msgs = []
        if im['patient_id'] != em['patient_id']:
            msgs.append(f"患者ID 不一致: {im['patient_id']} vs {em['patient_id']}")
        try: si, se = float(im['slice_thickness']), float(em['slice_thickness'])
        except: si = se = 0
        if si > 0 and se > 0 and abs(si - se) > 0.01:
            msgs.append(f"层厚不一致: {si} vs {se} mm")
        if im['num_slices'] != em['num_slices']:
            msgs.append(f"切片数不一致: {im['num_slices']} vs {em['num_slices']}")
        if msgs:
            QMessageBox.warning(self, "DICOM 校验", "  |  ".join(msgs)); return

        self.cb.setEnabled(False); self.ms.setEnabled(False)
        self.sts.setText("计算中 ...")
        self.wk = ComputeWorker(i, e, mesh=self.mesh_presets[self.ms.value()])
        self.wk.progress.connect(lambda m: self.sts.setText(m))
        self.wk.finished.connect(self._done); self.wk.error.connect(self._err); self.wk.start()

    def _done(self, d):
        self.cb.setEnabled(True); self.ms.setEnabled(True)
        self.viewer.set_data(d)
        mx, my, mz = d['mesh']
        self.sts.setText(f"肺容积 {d['lung_vol_ml']:.0f} mL  网格 [{mx}x{my}x{mz}]  "
                         f"{d['vmin']:.1f}% < 100 < {d['vmax']:.1f}%")
        self.sw['lung'].setText(f"肺容积: {d['lung_vol_ml']:.0f} mL")
        self.sw['msd'].setText(f"均值 ± SD (%): {d['mean_vc']:.2f} ± {d['std_vc']:.2f}")
        self.sw['pp'].setText(f"P5 / P95 (%): {d['p5']:.2f} / {d['p95']:.2f}")
        self.sw['low'].setText(f"低通气 (<95%): {d['low']:.1f}%")
        self.sw['high'].setText(f"高通气 (>105%): {d['high']:.1f}%")
        self.sw['mm'].setText(f"Mismatch (>-950 & <-856): {d['mismatch_ml']:.1f} mL")
        self.sw['tp'].setText(f"空气潴留 (-950~-856): {d['trap_ml']:.1f} mL")

    def _err(self, msg):
        self.cb.setEnabled(True); self.ms.setEnabled(True)
        self.sts.setText(f"错误: {msg}"); QMessageBox.critical(self, "计算失败", msg)

    def _exp(self):
        if self.viewer.data is None:
            QMessageBox.information(self, "提示", "请先完成计算"); return
        pm = self.viewer.img.pixmap()
        if pm is None:
            QMessageBox.warning(self, "提示", "无图像可导出"); return
        path, _ = QFileDialog.getSaveFileName(self, "导出", "lung_vc.png",
                                               "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)")
        if path:
            pm.save(path); self.sts.setText(f"已导出: {os.path.basename(path)}")

if __name__ == '__main__':
    app = QApplication(sys.argv); apply_palette(app)
    win = MainWindow(); win.show(); app.exec()
