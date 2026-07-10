#!/usr/bin/env python3
"""
Lung Volume Change Heatmap Viewer
Aligned with: Shima et al. (2023) Thorax 78(4):344-353
developed by christ.paul90@gmail.com
"""

import os, sys, glob, tempfile
import numpy as np
import SimpleITK as sitk
import pydicom

from PySide6.QtWidgets import (
    QApplication, QVBoxLayout, QHBoxLayout, QFileDialog,
    QLabel, QRadioButton, QButtonGroup, QProgressBar, QMessageBox,
    QWidget, QPushButton, QSlider, QStatusBar
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap, QImage

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PyCt6 import (
    CMainWindow, CButton, CLineEdit, CLabel, CFrame
)

# ── Mesh presets (dynamically computed from DICOM metadata) ──
TARGET_SPACINGS = [
    (80.0, 120.0),   # Level 1
    (50.0,  75.0),   # Level 2
    (35.0,  55.0),   # Level 3
    (24.0,  36.0),   # Level 4
    (18.0,  27.0),   # Level 5
]

def build_mesh_presets(size_x, size_y, size_z, sp_x, sp_y, sp_z):
    """Generate 5 mesh levels targeting consistent physical control-point spacing."""
    presets = {}
    for level, (tgt_xy, tgt_z) in enumerate(TARGET_SPACINGS, 1):
        nx = max(2, int(np.ceil(size_x * sp_x / tgt_xy)))
        ny = max(2, int(np.ceil(size_y * sp_y / tgt_xy)))
        nz = max(2, int(np.ceil(size_z * sp_z / tgt_z)))
        presets[level] = [nx, ny, nz]
    return presets

# ── Core computation functions (unchanged) ──

def load_ct_series(dicom_dir):
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dicom_dir)
    if not series_ids:
        raise ValueError(f"No DICOM series found in: {dicom_dir}")
    series_id = series_ids[0]
    dicom_files = reader.GetGDCMSeriesFileNames(dicom_dir, series_id)
    reader.SetFileNames(dicom_files)
    return reader.Execute()

def segment_lungs(ct_image, lower_thresh=-1000, upper_thresh=-400):
    binary = sitk.BinaryThreshold(ct_image,
        lowerThreshold=lower_thresh, upperThreshold=upper_thresh,
        insideValue=1, outsideValue=0)
    binary = sitk.BinaryMorphologicalOpening(binary, kernelRadius=[2, 2, 2])
    binary = sitk.BinaryFillhole(binary)
    connected = sitk.ConnectedComponent(binary)
    relabel = sitk.RelabelComponent(connected, minimumObjectSize=1000)
    return sitk.BinaryThreshold(relabel, lowerThreshold=1, upperThreshold=2,
                                insideValue=1, outsideValue=0)

def register_images(fixed_image, moving_image, mesh_size=(8, 8, 4), fixed_mask=None):
    fixed_image = sitk.Cast(fixed_image, sitk.sitkFloat32)
    moving_image = sitk.Cast(moving_image, sitk.sitkFloat32)
    if fixed_mask is not None:
        fixed_mask = sitk.Cast(fixed_mask, sitk.sitkUInt8)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMeanSquares()
    reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=100,
                              maximumNumberOfCorrections=5,
                              maximumNumberOfFunctionEvaluations=1000,
                              costFunctionConvergenceFactor=1e+7)
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0])
    reg.SetSmoothingSigmasAreSpecifiedInPhysicalUnits(True)
    tx = sitk.BSplineTransformInitializer(fixed_image, mesh_size)
    reg.SetInitialTransform(tx, inPlace=False)
    if fixed_mask is not None:
        reg.SetMetricFixedMask(fixed_mask)
    reg.SetInterpolator(sitk.sitkLinear)
    return reg.Execute(fixed_image, moving_image)

def compute_volume_change_map(fixed_image, transform):
    disp_field = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64,
        fixed_image.GetSize(), fixed_image.GetOrigin(),
        fixed_image.GetSpacing(), fixed_image.GetDirection())
    disp_field = sitk.Cast(disp_field, sitk.sitkVectorFloat32)
    jacobian = sitk.DisplacementFieldJacobianDeterminant(disp_field, useImageSpacing=True)
    return jacobian * 100.0

def slice_image_to_rgba(slice_2d, mask_2d, vmin, vmax, cmap_name='RdBu_r'):
    cmap = plt.get_cmap(cmap_name)
    valid = mask_2d > 0
    normalized = np.clip((slice_2d - vmin) / (vmax - vmin + 1e-10), 0, 1)
    rgba = cmap(normalized)
    rgba[~valid] = [0, 0, 0, 0]
    return (rgba * 255).astype(np.uint8)

def rgba_to_qimage(rgba):
    h, w, _ = rgba.shape
    return QImage(rgba.data.tobytes(), w, h, w * 4, QImage.Format_RGBA8888)

def render_overlay(ct_slice, heat_slice, mask_slice, vmin, vmax,
                   wl=-600, ww=1500):
    cmap = plt.get_cmap('RdBu_r')
    ct_min = wl - ww / 2
    ct_max = wl + ww / 2
    ct_clipped = np.clip((ct_slice.astype(np.float32) - ct_min) / (ct_max - ct_min + 1e-10), 0, 1)
    ct_gray = (ct_clipped * 255).astype(np.uint8)
    valid = mask_slice > 0
    h2d_norm = np.clip((heat_slice - vmin) / (vmax - vmin + 1e-10), 0, 1)
    color_overlay = cmap(h2d_norm)
    color_overlay = (color_overlay * 255).astype(np.uint8)
    alpha = (0.65 * valid.astype(np.float32))[:, :, None]
    ct_rgba = np.dstack([ct_gray, ct_gray, ct_gray,
                          np.full_like(ct_gray, 255, dtype=np.uint8)])
    result = ((1 - alpha) * ct_rgba + alpha * color_overlay).astype(np.uint8)
    result[:, :, 3] = 255
    return result

def get_dcm_meta(dicom_dir):
    dcm_files = sorted(glob.glob(os.path.join(dicom_dir, '*.dcm')))
    if not dcm_files:
        dcm_files = sorted([os.path.join(dicom_dir, f) for f in os.listdir(dicom_dir)
                           if os.path.isfile(os.path.join(dicom_dir, f))])
    ds = pydicom.dcmread(dcm_files[0], force=True)
    pid = str(getattr(ds, 'PatientID', 'UNKNOWN')).strip()
    thickness = str(getattr(ds, 'SliceThickness', '0'))
    instance_numbers = set()
    for f in dcm_files[:2000]:
        try:
            d = pydicom.dcmread(f, force=True, stop_before_pixels=True)
            ino = getattr(d, 'InstanceNumber', None)
            if ino is not None:
                instance_numbers.add(int(ino))
        except Exception:
            pass
    return {'patient_id': pid, 'slice_thickness': thickness,
            'num_slices': len(instance_numbers) if instance_numbers else len(dcm_files),
            'file_count': len(dcm_files)}

# ── Computation Worker ──

class ComputeWorker(QThread):
    progress = Signal(str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, insp_dir, exp_dir, mesh=(8, 8, 4)):
        super().__init__()
        self.insp_dir = insp_dir
        self.exp_dir = exp_dir
        self.mesh = mesh

    def run(self):
        try:
            self.progress.emit("加载吸气相 CT ...")
            insp_img = load_ct_series(self.insp_dir)
            self.progress.emit("加载呼气相 CT ...")
            exp_img = load_ct_series(self.exp_dir)
            self.progress.emit("分割肺实质 ...")
            lung_mask = segment_lungs(insp_img, -1000, -400)
            self.progress.emit("配准双相肺组织 (请稍候) ...")
            insp_lung   = sitk.Cast(insp_img, sitk.sitkFloat32)
            exp_lung    = sitk.Cast(exp_img, sitk.sitkFloat32)
            lung_mask_f = sitk.Cast(lung_mask, sitk.sitkFloat32)
            insp_lung   = sitk.Multiply(insp_lung, lung_mask_f)
            exp_lung    = sitk.Multiply(exp_lung, lung_mask_f)
            transform = register_images(insp_lung, exp_lung,
                                        mesh_size=self.mesh, fixed_mask=lung_mask)
            self.progress.emit("计算体积变化图 (J x 100) ...")
            vol_change = compute_volume_change_map(insp_lung, transform)
            self.progress.emit("掩膜非肺实质体素 ...")
            vol_change = sitk.Mask(vol_change, lung_mask, outsideValue=0.0, maskingValue=0.0)
            vol_arr = sitk.GetArrayFromImage(vol_change)
            mask_arr = sitk.GetArrayFromImage(lung_mask)
            valid = mask_arr > 0
            vmin_val = float(np.percentile(vol_arr[valid], 1))
            vmax_val = float(np.percentile(vol_arr[valid], 99))
            voxel_vol = float(np.prod(insp_img.GetSpacing()))
            lung_voxels = int(mask_arr.sum())
            lung_vol_ml = lung_voxels * voxel_vol / 1000.0

            self.progress.emit("计算 mismatch / 空气潴留 ...")
            exp_warped = sitk.Resample(sitk.Cast(exp_img, sitk.sitkFloat32),
                                        insp_img, transform, sitk.sitkLinear, -1024.0)
            insp_full = sitk.GetArrayFromImage(insp_img)
            exp_w = sitk.GetArrayFromImage(exp_warped)
            mismatch_mask = (insp_full > -950) & (exp_w < -856) & (mask_arr.astype(bool))
            mismatch_voxels = int(mismatch_mask.sum())
            mismatch_ml = mismatch_voxels * voxel_vol / 1000.0
            trap_mask = (exp_w >= -950) & (exp_w <= -856) & (mask_arr.astype(bool))
            trap_voxels = int(trap_mask.sum())
            trap_ml = trap_voxels * voxel_vol / 1000.0

            self.progress.emit("计算统计参数 ...")
            vc_valid = vol_arr[valid]
            mean_vc = float(np.mean(vc_valid))
            std_vc  = float(np.std(vc_valid))
            p5_vc   = float(np.percentile(vc_valid, 5))
            p95_vc  = float(np.percentile(vc_valid, 95))
            low_vent_pct = float(np.sum(vc_valid < 95) / len(vc_valid) * 100)
            high_vent_pct = float(np.sum(vc_valid > 105) / len(vc_valid) * 100)

            self.progress.emit("准备 CT 叠加数据 ...")
            ct_arr = sitk.GetArrayFromImage(insp_img)
            spacing = tuple(float(s) for s in insp_img.GetSpacing())
            self.progress.emit(f"完成 — 肺容积: {lung_vol_ml:.1f} mL")
            self.finished.emit({
                'vol_arr': vol_arr, 'mask_arr': mask_arr, 'ct_arr': ct_arr,
                'spacing': spacing, 'vmin': vmin_val, 'vmax': vmax_val,
                'shape': vol_arr.shape, 'lung_vol_ml': lung_vol_ml,
                'lung_voxels': lung_voxels, 'mesh': self.mesh,
                'mean_vc': mean_vc, 'std_vc': std_vc,
                'p5_vc': p5_vc, 'p95_vc': p95_vc,
                'low_vent_pct': low_vent_pct, 'high_vent_pct': high_vent_pct,
                'mismatch_ml': mismatch_ml, 'trap_ml': trap_ml,
            })
        except Exception as e:
            self.error.emit(str(e))

# ── Slice Viewer ──

class SliceViewer(QWidget):
    def __init__(self, master):
        super().__init__(master)
        self.data = None
        self.current_axis = 'coronal'
        self.overlay_enabled = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(320)
        self.image_label.setStyleSheet(
            "background-color: #121212; border: 1px solid #333; border-radius: 4px;")
        self.info_label = QLabel("就绪")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_label.setStyleSheet("color: #888; font-size: 11px;")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slide)
        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.info_label)
        layout.addWidget(self.slider)

    def set_data(self, data):
        self.data = data
        self.slider.setEnabled(True)
        self._update_slider_range()

    def toggle_overlay(self, enabled):
        self.overlay_enabled = enabled
        self._render_current()

    def _update_slider_range(self):
        if self.data is None: return
        shape = {'axial': 0, 'coronal': 1, 'sagittal': 2}[self.current_axis]
        n = self.data['vol_arr'].shape[shape]
        self.slider.setRange(0, n - 1)
        self.slider.setValue(n // 2)

    def switch_axis(self, axis):
        self.current_axis = axis
        self._update_slider_range()
        self._render_current()

    def _on_slide(self):
        self._render_current()

    def _render_current(self):
        if self.data is None: return
        idx = self.slider.value()
        vol = self.data['vol_arr']
        mask = self.data['mask_arr']
        ct   = self.data['ct_arr']
        sx, sy, sz = self.data['spacing']
        vmin, vmax = self.data['vmin'], self.data['vmax']
        names = {'axial': '轴位', 'coronal': '冠状', 'sagittal': '矢状'}

        if self.current_axis == 'axial':
            s2d = vol[idx, :, :]; m2d = mask[idx, :, :]; ct2d = ct[idx, :, :]
            h_sp, w_sp = sy, sx; n = vol.shape[0]
        elif self.current_axis == 'coronal':
            s2d = np.flipud(vol[:, idx, :])
            m2d = np.flipud(mask[:, idx, :])
            ct2d = np.flipud(ct[:, idx, :])
            h_sp, w_sp = sz, sx; n = vol.shape[1]
        else:  # sagittal
            s2d = np.flipud(vol[:, :, idx])
            m2d = np.flipud(mask[:, :, idx])
            ct2d = np.flipud(ct[:, :, idx])
            h_sp, w_sp = sz, sy; n = vol.shape[2]

        self.info_label.setText(f"{names[self.current_axis]}  第 {idx+1}/{n} 层  |  {vmin:.1f}% – {vmax:.1f}%")

        if self.overlay_enabled:
            rgba = render_overlay(ct2d, s2d, m2d, vmin, vmax)
        else:
            rgba = slice_image_to_rgba(s2d, m2d, vmin, vmax)

        pix_h, pix_w = rgba.shape[:2]
        aspect = (pix_h * h_sp) / (pix_w * w_sp + 1e-10)
        lw = self.image_label.width() or 600
        lh = self.image_label.height() or 450
        if lw / lh > aspect:
            dw, dh = int(lh * aspect), lh
        else:
            dw, dh = lw, int(lw / aspect)
        qimg = rgba_to_qimage(rgba)
        pm = QPixmap.fromImage(qimg).scaled(max(dw,1), max(dh,1),
                                            Qt.AspectRatioMode.IgnoreAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(pm)

# ── Main Window ──

LOGO_PATH = os.path.join(getattr(sys, '_MEIPASS', os.path.dirname(__file__)), 'logo.png')
DEFAULT_ICON = LOGO_PATH if os.path.exists(LOGO_PATH) else None

class MainWindow(CMainWindow):
    AXIS_MAP = {'冠状': 'coronal', '矢状': 'sagittal', '轴位': 'axial'}

    def __init__(self):
        super().__init__(width=1120, height=780,
                         title="肺容积变化热力图 — Shima et al. (2023)",
                         icon=DEFAULT_ICON)
        self.main_layout = QVBoxLayout()
        self.main_layout.setSpacing(6)
        self.main_layout.setContentsMargins(12, 10, 12, 10)
        self.mesh_presets = build_mesh_presets(512, 512, 46, 0.574, 0.574, 5.0)

        # ── Header ──
        header = CLabel(self, width=1080, height=24,
                        text="CT 肺容积变化  |  V(%) = J × 100  (100 = 无变化, <100 = 收缩, >100 = 膨胀)",
                        font_size=12, font_style="bold")
        header.label().setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.label().setStyleSheet("color: #aaa; padding: 4px;")
        self.main_layout.addWidget(header)

        # ── Input Row ──
        input_row = QHBoxLayout()
        input_row.setSpacing(10)

        insp_frame = CFrame(self, width=440, height=70, corner_radius=4)
        insp_inner = QVBoxLayout()
        insp_inner.setContentsMargins(8, 4, 8, 4)
        insp_inner.setSpacing(4)
        insp_label = CLabel(insp_frame, text="吸气相", width=400, height=18,
                            font_size=10, font_style="bold")
        self.insp_edit = CLineEdit(insp_frame, width=340, height=28,
                                   placeholder_text="吸气相", font_size=10,
                                   text_color=("rgb(0,0,0)", "rgb(240,240,240)"),
                                   placeholder_text_color=("rgb(140,140,140)", "rgb(150,150,150)"))
        insp_btn = CButton(insp_frame, width=68, height=28, text="吸气相", font_size=10,
                           command=lambda: self._browse(self.insp_edit))
        insp_h = QHBoxLayout()
        insp_h.setSpacing(4)
        insp_h.addWidget(self.insp_edit)
        insp_h.addWidget(insp_btn)
        insp_inner.addWidget(insp_label)
        insp_inner.addLayout(insp_h)
        insp_frame.setLayout(insp_inner)

        exp_frame = CFrame(self, width=440, height=70, corner_radius=4)
        exp_inner = QVBoxLayout()
        exp_inner.setContentsMargins(8, 4, 8, 4)
        exp_inner.setSpacing(4)
        exp_label = CLabel(exp_frame, text="呼气相", width=400, height=18,
                           font_size=10, font_style="bold")
        self.exp_edit = CLineEdit(exp_frame, width=340, height=28,
                                  placeholder_text="呼气相", font_size=10,
                                  text_color=("rgb(0,0,0)", "rgb(240,240,240)"),
                                  placeholder_text_color=("rgb(140,140,140)", "rgb(150,150,150)"))
        exp_btn = CButton(exp_frame, width=68, height=28, text="呼气相", font_size=10,
                          command=lambda: self._browse(self.exp_edit))
        exp_h = QHBoxLayout()
        exp_h.setSpacing(4)
        exp_h.addWidget(self.exp_edit)
        exp_h.addWidget(exp_btn)
        exp_inner.addWidget(exp_label)
        exp_inner.addLayout(exp_h)
        exp_frame.setLayout(exp_inner)

        self.calc_btn = CButton(self, width=160, height=70, text="开始计算",
                                font_size=15, font_style="bold",
                                command=self._start_compute)

        input_row.addWidget(insp_frame)
        input_row.addWidget(exp_frame)
        input_row.addWidget(self.calc_btn)
        self.main_layout.addLayout(input_row)

        # ── Progress ──
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_label = CLabel(self, width=1080, height=18, text="", font_size=10)
        self.main_layout.addWidget(self.progress_bar)
        self.main_layout.addWidget(self.progress_label)

        # ── Mesh Resolution Slider ──
        mesh_row = QHBoxLayout()
        mesh_row.setSpacing(8)
        mesh_label = CLabel(self, width=50, height=22, text="配准精度:", font_size=10)
        mesh_row.addWidget(mesh_label)
        self.mesh_slider = QSlider(Qt.Orientation.Horizontal)
        self.mesh_slider.setRange(1, 5)
        self.mesh_slider.setValue(3)
        self.mesh_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.mesh_slider.setTickInterval(1)
        self.mesh_slider.setFixedWidth(160)
        mesh_row.addWidget(self.mesh_slider)
        self.mesh_value_label = CLabel(self, width=80, height=22, text="3  [8x8x4]", font_size=10)
        self.mesh_value_label.label().setStyleSheet("color: #aaa; font-weight: bold;")
        mesh_row.addWidget(self.mesh_value_label)
        self.mesh_spacing_label = CLabel(self, width=240, height=22,
                                         text="XY≈36.7mm  Z≈57.5mm", font_size=9)
        self.mesh_spacing_label.label().setStyleSheet("color: #777;")
        mesh_row.addWidget(self.mesh_spacing_label)
        mesh_row.addStretch()
        self.mesh_slider.valueChanged.connect(self._on_mesh_changed)
        self.main_layout.addLayout(mesh_row)

        mesh_hint = CLabel(self, width=1080, height=16,
                           text="控制 B-spline 控制点间距：档位越高网格越密、配准越精细，但计算时间更长",
                           font_size=8)
        mesh_hint.label().setStyleSheet("color: #666; padding-left: 58px;")
        self.main_layout.addWidget(mesh_hint)

        # ── View Controls ──
        controls = QHBoxLayout()
        controls.setSpacing(6)

        view_label = CLabel(self, width=45, height=26, text="视图:", font_size=11)
        controls.addWidget(view_label)
        self.view_btns = QButtonGroup(self)
        for name in ['冠状', '矢状', '轴位']:
            rb = QRadioButton(name)
            rb.setStyleSheet("color: #ccc; font-size: 11px; padding: 2px 4px;")
            self.view_btns.addButton(rb)
            controls.addWidget(rb)
            rb.toggled.connect(self._on_axis_changed)
        self.view_btns.buttons()[0].setChecked(True)

        controls.addSpacing(16)

        self.overlay_btn = CButton(self, width=100, height=26, text="原始图叠加",
                                   font_size=10, font_style="bold")
        self.overlay_btn.button().setCheckable(True)
        self.overlay_btn.button().toggled.connect(lambda c: self._on_overlay_toggled(c))
        controls.addWidget(self.overlay_btn)

        export_btn = CButton(self, width=80, height=26, text="导出图片", font_size=10)
        export_btn.button().clicked.connect(self._export_image)
        controls.addWidget(export_btn)

        self.colorbar_info = CLabel(self, width=480, height=26, text="", font_size=10)
        controls.addWidget(self.colorbar_info)

        controls.addStretch()
        credit = CLabel(self, width=210, height=26,
                        text="developed by christ.paul90@gmail.com",
                        font_size=9)
        credit.label().setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(credit)

        self.main_layout.addLayout(controls)

        # ── Stats Panel ──
        stats_frame = QWidget(self)
        stats_frame.setStyleSheet(
            "QWidget { background-color: palette(window); border: 1px solid #444; "
            "border-radius: 4px; }")
        stats_frame.setFixedHeight(70)
        stats_outer = QVBoxLayout(stats_frame)
        stats_outer.setContentsMargins(12, 3, 12, 3)
        stats_outer.setSpacing(2)

        def _make_stat(text):
            lbl = QLabel(text)
            lbl.setStyleSheet("color: #ff4444; font-size: 9px; font-family: Verdana; "
                              "border: none; background: transparent;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            return lbl

        self.stat_lung = _make_stat("肺容积: --")
        self.stat_mean = _make_stat("均值: --")
        self.stat_sd   = _make_stat("SD: --")
        self.stat_p5   = _make_stat("P5: --")
        self.stat_p95  = _make_stat("P95: --")
        self.stat_low  = _make_stat("低通气<95%: --")
        self.stat_high = _make_stat("高通气>105%: --")
        self.stat_mismatch = _make_stat("Mismatch (> -950 / < -856): --")
        self.stat_trap = _make_stat("空气潴留 (-950~-856): --")

        row1 = QHBoxLayout(); row1.setSpacing(16)
        for w in [self.stat_lung, self.stat_mean, self.stat_sd, self.stat_p5]:
            row1.addWidget(w)
        row1.addStretch()
        row2 = QHBoxLayout(); row2.setSpacing(16)
        for w in [self.stat_p95, self.stat_low, self.stat_high]:
            row2.addWidget(w)
        row2.addStretch()
        row3 = QHBoxLayout(); row3.setSpacing(16)
        row3.addWidget(self.stat_mismatch)
        row3.addWidget(self.stat_trap)
        row3.addStretch()
        stats_outer.addLayout(row1)
        stats_outer.addLayout(row2)
        stats_outer.addLayout(row3)
        self.main_layout.addWidget(stats_frame)

        # ── Viewer ──
        self.viewer = SliceViewer(self)
        self.main_layout.addWidget(self.viewer, 1)

        self.setLayout(self.main_layout)

    def _on_mesh_changed(self, level):
        mesh = self.mesh_presets[level]
        nx, ny, nz = mesh
        sx = getattr(self, '_mesh_sp_x', 0.574)
        sy = getattr(self, '_mesh_sp_y', 0.574)
        sz = getattr(self, '_mesh_sp_z', 5.0)
        mx = getattr(self, '_mesh_mx', 512)
        mz = getattr(self, '_mesh_mz', 46)
        self.mesh_value_label.label().setText(f"{level}  [{nx}x{ny}x{nz}]")
        self.mesh_spacing_label.label().setText(
            f"XY≈{mx*sx/nx:.1f}mm  Z≈{mz*sz/nz:.1f}mm  (控制点 {nx*ny*nz})")

    def _update_mesh_from_insp(self):
        try:
            d = self.insp_edit.line_edit().text().strip()
            if not d or not os.path.isdir(d): return
            meta = get_dcm_meta(d)
        except Exception:
            return
        try:
            dcm_f = glob.glob(os.path.join(d, '*.dcm')) or [
                os.path.join(d, f) for f in os.listdir(d)
                if os.path.isfile(os.path.join(d, f))]
            ds = pydicom.dcmread(dcm_f[0], force=True)
            rows = int(getattr(ds, 'Rows', 512))
            cols = int(getattr(ds, 'Columns', 512))
            ps = getattr(ds, 'PixelSpacing', [0.574, 0.574])
            sp_y, sp_x = float(ps[0]), float(ps[1])
            sp_z = float(getattr(ds, 'SliceThickness', 5.0))
            self._mesh_mx, self._mesh_mz = cols, meta['num_slices']
            self._mesh_sp_x, self._mesh_sp_y, self._mesh_sp_z = sp_x, sp_y, sp_z
            self.mesh_presets = build_mesh_presets(cols, rows, meta['num_slices'], sp_x, sp_y, sp_z)
            self._on_mesh_changed(self.mesh_slider.value())
        except Exception:
            pass

    def _browse(self, edit):
        d = QFileDialog.getExistingDirectory(self, "选择 DICOM 目录")
        if d:
            edit.line_edit().setText(d)
            if edit is self.insp_edit:
                self._update_mesh_from_insp()

    def _start_compute(self):
        insp = self.insp_edit.line_edit().text().strip()
        exp  = self.exp_edit.line_edit().text().strip()
        if not insp or not exp:
            QMessageBox.warning(self, "警告", "请选择吸气相和呼气相两个目录")
            return
        if not os.path.isdir(insp):
            QMessageBox.warning(self, "警告", f"无效路径: {insp}")
            return
        if not os.path.isdir(exp):
            QMessageBox.warning(self, "警告", f"无效路径: {exp}")
            return
        try:
            im = get_dcm_meta(insp); em = get_dcm_meta(exp)
        except Exception as e:
            QMessageBox.warning(self, "DICOM 读取错误", str(e)); return
        mismatches = []
        if im['patient_id'] != em['patient_id']:
            mismatches.append(f"患者ID: {im['patient_id']} vs {em['patient_id']}")
        try: si, se = float(im['slice_thickness']), float(em['slice_thickness'])
        except: si = se = 0
        if si > 0 and se > 0 and abs(si - se) > 0.01:
            mismatches.append(f"层厚: {si} vs {se} mm")
        if im['num_slices'] != em['num_slices']:
            mismatches.append(f"切片数: {im['num_slices']} vs {em['num_slices']}")
        if mismatches:
            QMessageBox.warning(self, "DICOM 校验失败",
                                "不匹配:\n" + "\n".join(mismatches)); return

        self.calc_btn.button().setEnabled(False)
        self.mesh_slider.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_label.label().setText("计算中 ...")
        self.worker = ComputeWorker(insp, exp, mesh=self.mesh_presets[self.mesh_slider.value()])
        self.worker.progress.connect(lambda m: self.progress_label.label().setText(m))
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_finished(self, data):
        self.progress_bar.setVisible(False)
        self.progress_label.label().setText("")
        self.calc_btn.button().setEnabled(True)
        self.mesh_slider.setEnabled(True)
        self.viewer.set_data(data)
        mx, my, mz = data['mesh']
        self.colorbar_info.label().setText(
            f"肺容积: {data['lung_vol_ml']:.0f} mL  |  "
            f"网格 [{mx}x{my}x{mz}]  |  "
            f"{data['vmin']:.1f}%  < 100 = 无变化 <  {data['vmax']:.1f}%")
        self.stat_lung.setText(f"肺容积: {data['lung_vol_ml']:.0f} mL")
        self.stat_mean.setText(f"均值: {data['mean_vc']:.2f}%")
        self.stat_sd.setText(f"SD: {data['std_vc']:.2f}%")
        self.stat_p5.setText(f"P5: {data['p5_vc']:.2f}%")
        self.stat_p95.setText(f"P95: {data['p95_vc']:.2f}%")
        self.stat_low.setText(f"低通气<95%: {data['low_vent_pct']:.1f}%")
        self.stat_high.setText(f"高通气>105%: {data['high_vent_pct']:.1f}%")
        self.stat_mismatch.setText(f"Mismatch (> -950 / < -856): {data['mismatch_ml']:.1f} mL")
        self.stat_trap.setText(f"空气潴留 (-950~-856): {data['trap_ml']:.1f} mL")
        btn = self.view_btns.checkedButton()
        if btn:
            self.viewer.switch_axis(self.AXIS_MAP[btn.text()])

    def _on_error(self, msg):
        self.progress_bar.setVisible(False)
        self.progress_label.label().setText("")
        self.calc_btn.button().setEnabled(True)
        self.mesh_slider.setEnabled(True)
        QMessageBox.critical(self, "错误", f"计算失败:\n{msg}")

    def _on_axis_changed(self):
        if not hasattr(self, 'viewer') or self.viewer.data is None: return
        btn = self.view_btns.checkedButton()
        if btn:
            self.viewer.switch_axis(self.AXIS_MAP[btn.text()])

    def _on_overlay_toggled(self, checked):
        if hasattr(self, 'viewer'):
            self.viewer.toggle_overlay(checked)

    def _export_image(self):
        if not hasattr(self, 'viewer') or self.viewer.data is None:
            QMessageBox.information(self, "提示", "请先完成计算再导出图片")
            return
        pixmap = self.viewer.image_label.pixmap()
        if pixmap is None:
            QMessageBox.warning(self, "提示", "当前无图像可导出")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出图片", "lung_heatmap.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)")
        if path:
            pixmap.save(path)
            self.progress_label.label().setText(f"已导出: {os.path.basename(path)}")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    app.exec()
