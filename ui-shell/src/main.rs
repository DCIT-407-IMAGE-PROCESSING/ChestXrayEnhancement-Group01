#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const EMBEDDED_DATASET_ZIP: &[u8] = include_bytes!("../assets/dataset_512.zip");

use base64::Engine;
use eframe::egui;
use serde::{Deserialize, Serialize};

fn materialize_embedded_bundle() -> Option<PathBuf> {
    let target = std::env::temp_dir().join("chest_xray_dataset_512.zip");
    let already_ok = std::fs::metadata(&target)
        .map(|m| m.len() == EMBEDDED_DATASET_ZIP.len() as u64)
        .unwrap_or(false);
    if already_ok {
        return Some(target);
    }
    if std::fs::write(&target, EMBEDDED_DATASET_ZIP).is_ok() {
        return Some(target);
    }
    None
}

#[derive(Debug, Clone, Deserialize)]
struct ImageEntry {
    id: String,
    name: String,
    label: String,
    source: String,
}

#[derive(Debug, Clone, Deserialize)]
struct NoRefMetrics {
    rms_contrast: f64,
    entropy: f64,
    dynamic_range: f64,
    sharpness: f64,
    eme: f64,
    brightness_shift: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RefMetrics {
    #[serde(rename = "PSNR")]
    psnr: f64,
    #[serde(rename = "SSIM")]
    ssim: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct BenchmarkRow {
    method: String,
    rms_contrast: f64,
    entropy: f64,
    dynamic_range: f64,
    sharpness: f64,
    eme: f64,
    brightness_shift: f64,
    psnr: f64,
    ssim: f64,
    ms: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum BridgeRequest {
    ListImages,
    Process {
        image_id: String,
        degradation: String,
        method: String,
        gamma: f32,
        clip_limit: f32,
        tile_grid: i32,
        amount: f32,
        exclude_border: bool,
    },
    Benchmark {
        n: i32,
        use_gpu: bool,
    },
}

enum WorkerEvent {
    ImageList {
        images: Vec<ImageEntry>,
        device: String,
    },
    Processed {
        elapsed_ms: f64,
        original_metrics: NoRefMetrics,
        enhanced_metrics: NoRefMetrics,
        reference_metrics: RefMetrics,
        original_hist: Vec<f32>,
        enhanced_hist: Vec<f32>,
        original_img: egui::ColorImage,
        input_img: egui::ColorImage,
        enhanced_img: egui::ColorImage,
        diff_img: egui::ColorImage,
    },
    BenchmarkDone {
        source: String,
        device: String,
        total_ms: f64,
        rows: Vec<BenchmarkRow>,
        preview_name: String,
        previews: Vec<(String, egui::ColorImage)>,
    },
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Compare,
    Benchmark,
}

struct XrayApp {
    tx: Sender<BridgeRequest>,
    rx: Receiver<WorkerEvent>,

    active_tab: ActiveTab,
    images: Vec<ImageEntry>,
    selected_idx: usize,

    degradation: String,
    method: String,
    gamma: f32,
    clip_limit: f32,
    tile_grid: i32,
    amount: f32,
    exclude_border: bool,
    show_diff: bool,

    dirty: bool,
    in_flight: bool,
    bench_in_flight: bool,
    bench_n: i32,
    use_gpu: bool,
    device_label: String,
    bench_total_ms: Option<f64>,

    last_error: Option<String>,
    elapsed_ms: Option<f64>,
    original_metrics: Option<NoRefMetrics>,
    enhanced_metrics: Option<NoRefMetrics>,
    reference_metrics: Option<RefMetrics>,
    original_hist: Vec<f32>,
    enhanced_hist: Vec<f32>,

    tex_original: Option<egui::TextureHandle>,
    tex_input: Option<egui::TextureHandle>,
    tex_enhanced: Option<egui::TextureHandle>,
    tex_diff: Option<egui::TextureHandle>,

    bench_source: String,
    bench_rows: Vec<BenchmarkRow>,
    bench_preview_name: String,
    bench_previews: Vec<(String, egui::TextureHandle)>,
}

fn find_project_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            if ancestor.join("scripts").join("ui_bridge.py").exists() {
                return ancestor.to_path_buf();
            }
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for ancestor in cwd.ancestors() {
        if ancestor.join("scripts").join("ui_bridge.py").exists() {
            return ancestor.to_path_buf();
        }
    }
    cwd
}

fn new_hidden_command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

fn decode_png_b64(b64: &str) -> Result<egui::ColorImage, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("base64 decode error: {e}"))?;
    let dyn_img = image::load_from_memory(&bytes).map_err(|e| format!("png decode error: {e}"))?;
    let rgba = dyn_img.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Ok(egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}

fn spawn_python_worker(
    project_root: PathBuf,
    rx_req: Receiver<BridgeRequest>,
    tx_evt: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    thread::spawn(move || {
        let bridge_path = project_root.join("scripts").join("ui_bridge.py");
        let python_cmd = detect_python(&project_root);

        let mut cmd = new_hidden_command(&python_cmd);
        cmd.arg("-u")
            .arg(&bridge_path)
            .current_dir(&project_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(bundle_path) = materialize_embedded_bundle() {
            cmd.env("CHEST_XRAY_BUNDLE", bundle_path);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = tx_evt.send(WorkerEvent::Error(format!(
                    "Failed to launch Python bridge ({} {}): {e}",
                    python_cmd,
                    bridge_path.display()
                )));
                ctx.request_repaint();
                return;
            }
        };

        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut stderr = child.stderr.take();
        let mut reader = BufReader::new(stdout);

        let read_stderr = |stderr_opt: &mut Option<std::process::ChildStderr>| -> String {
            use std::io::Read;
            if let Some(mut err) = stderr_opt.take() {
                let mut buf = String::new();
                let _ = err.read_to_string(&mut buf);
                let trimmed = buf.trim().to_string();
                if !trimmed.is_empty() {
                    return trimmed;
                }
            }
            String::new()
        };

        for req in rx_req {
            let is_list = matches!(req, BridgeRequest::ListImages);
            let is_bench = matches!(req, BridgeRequest::Benchmark { .. });

            let line = match serde_json::to_string(&req) {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx_evt.send(WorkerEvent::Error(format!("Serialize error: {e}")));
                    ctx.request_repaint();
                    continue;
                }
            };

            if writeln!(stdin, "{line}").is_err() || stdin.flush().is_err() {
                let err_detail = read_stderr(&mut stderr);
                let msg = if err_detail.is_empty() {
                    format!("Python bridge ({python_cmd}) exited unexpectedly.")
                } else {
                    format!("Python bridge ({python_cmd}) error:\n{err_detail}")
                };
                let _ = tx_evt.send(WorkerEvent::Error(msg));
                ctx.request_repaint();
                break;
            }

            let mut resp_line = String::new();
            match reader.read_line(&mut resp_line) {
                Ok(0) => {
                    let err_detail = read_stderr(&mut stderr);
                    let msg = if err_detail.is_empty() {
                        format!("Python bridge ({python_cmd}) closed stdout.")
                    } else {
                        format!("Python bridge ({python_cmd}) failed:\n{err_detail}")
                    };
                    let _ = tx_evt.send(WorkerEvent::Error(msg));
                    ctx.request_repaint();
                    break;
                }
                Err(e) => {
                    let _ = tx_evt.send(WorkerEvent::Error(format!("Read error: {e}")));
                    ctx.request_repaint();
                    break;
                }
                Ok(_) => {}
            }

            let val: serde_json::Value = match serde_json::from_str(&resp_line) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx_evt.send(WorkerEvent::Error(format!("Invalid JSON from bridge: {e}")));
                    ctx.request_repaint();
                    continue;
                }
            };

            if !val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
                let msg = val
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown bridge error")
                    .to_string();
                let _ = tx_evt.send(WorkerEvent::Error(msg));
                ctx.request_repaint();
                continue;
            }

            let event = if is_list {
                let device = val["device"].as_str().unwrap_or("CPU").to_string();
                match serde_json::from_value::<Vec<ImageEntry>>(val["images"].clone()) {
                    Ok(list) => WorkerEvent::ImageList {
                        images: list,
                        device,
                    },
                    Err(e) => WorkerEvent::Error(format!("Bad image list: {e}")),
                }
            } else if is_bench {
                let source = val["source"].as_str().unwrap_or("dataset").to_string();
                let device = val["device"].as_str().unwrap_or("CPU").to_string();
                let total_ms = val["total_ms"].as_f64().unwrap_or(0.0);
                let preview_name = val["preview_name"].as_str().unwrap_or("").to_string();
                let mut previews = Vec::new();
                if let Some(arr) = val["previews"].as_array() {
                    for item in arr {
                        if let (Some(m), Some(b64)) =
                            (item["method"].as_str(), item["png"].as_str())
                        {
                            if let Ok(img) = decode_png_b64(b64) {
                                previews.push((m.to_string(), img));
                            }
                        }
                    }
                }
                match serde_json::from_value::<Vec<BenchmarkRow>>(val["rows"].clone()) {
                    Ok(rows) => WorkerEvent::BenchmarkDone {
                        source,
                        device,
                        total_ms,
                        rows,
                        preview_name,
                        previews,
                    },
                    Err(e) => WorkerEvent::Error(format!("Bad benchmark rows: {e}")),
                }
            } else {
                parse_process_event(&val)
            };

            let _ = tx_evt.send(event);
            ctx.request_repaint();
        }

        let _ = child.kill();
    });
}

fn python_has_deps(cmd: &str) -> bool {
    new_hidden_command(cmd)
        .args(["-c", "import cv2, numpy, pandas"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn detect_python(project_root: &Path) -> String {
    let mut candidates: Vec<String> = Vec::new();

    if let Ok(explicit) = std::env::var("CHEST_XRAY_PYTHON") {
        if !explicit.trim().is_empty() {
            candidates.push(explicit);
        }
    }
    if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
        let vp = PathBuf::from(&venv);
        candidates.push(vp.join("Scripts").join("python.exe").to_string_lossy().to_string());
        candidates.push(vp.join("bin").join("python").to_string_lossy().to_string());
    }

    for rel in [
        project_root.join(".venv").join("Scripts").join("python.exe"),
        project_root.join("venv").join("Scripts").join("python.exe"),
        PathBuf::from(r"C:\venvs\dev\Scripts\python.exe"),
        PathBuf::from(r"C:\venvs\imageproc\Scripts\python.exe"),
    ] {
        if rel.exists() {
            candidates.push(rel.to_string_lossy().to_string());
        }
    }

    candidates.push("python".to_string());
    candidates.push("python3".to_string());

    for cand in &candidates {
        if python_has_deps(cand) {
            return cand.clone();
        }
    }

    candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| "python".to_string())
}

fn parse_process_event(val: &serde_json::Value) -> WorkerEvent {
    let parse = || -> Result<WorkerEvent, String> {
        let elapsed_ms = val["elapsed_ms"].as_f64().unwrap_or(0.0);
        let original_metrics: NoRefMetrics =
            serde_json::from_value(val["original_metrics"].clone()).map_err(|e| e.to_string())?;
        let enhanced_metrics: NoRefMetrics =
            serde_json::from_value(val["enhanced_metrics"].clone()).map_err(|e| e.to_string())?;
        let reference_metrics: RefMetrics =
            serde_json::from_value(val["reference_metrics"].clone()).map_err(|e| e.to_string())?;
        let original_hist: Vec<f32> =
            serde_json::from_value(val["original_hist"].clone()).map_err(|e| e.to_string())?;
        let enhanced_hist: Vec<f32> =
            serde_json::from_value(val["enhanced_hist"].clone()).map_err(|e| e.to_string())?;

        let original_img = decode_png_b64(val["original_png"].as_str().unwrap_or_default())?;
        let input_img = decode_png_b64(val["input_png"].as_str().unwrap_or_default())?;
        let enhanced_img = decode_png_b64(val["enhanced_png"].as_str().unwrap_or_default())?;
        let diff_img = decode_png_b64(val["diff_png"].as_str().unwrap_or_default())?;

        Ok(WorkerEvent::Processed {
            elapsed_ms,
            original_metrics,
            enhanced_metrics,
            reference_metrics,
            original_hist,
            enhanced_hist,
            original_img,
            input_img,
            enhanced_img,
            diff_img,
        })
    };

    match parse() {
        Ok(ev) => ev,
        Err(e) => WorkerEvent::Error(format!("Failed parsing processed image: {e}")),
    }
}

impl XrayApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let (tx_req, rx_req) = mpsc::channel();
        let (tx_evt, rx_evt) = mpsc::channel();

        let root = find_project_root();
        spawn_python_worker(root, rx_req, tx_evt, cc.egui_ctx.clone());

        let _ = tx_req.send(BridgeRequest::ListImages);

        Self {
            tx: tx_req,
            rx: rx_evt,
            active_tab: ActiveTab::Compare,
            images: Vec::new(),
            selected_idx: 0,
            degradation: "none".to_string(),
            method: "clahe".to_string(),
            gamma: 1.5,
            clip_limit: 2.0,
            tile_grid: 8,
            amount: 1.0,
            exclude_border: true,
            show_diff: false,
            dirty: false,
            in_flight: false,
            bench_in_flight: false,
            bench_n: 10,
            use_gpu: true,
            device_label: "Detecting...".to_string(),
            bench_total_ms: None,
            last_error: None,
            elapsed_ms: None,
            original_metrics: None,
            enhanced_metrics: None,
            reference_metrics: None,
            original_hist: Vec::new(),
            enhanced_hist: Vec::new(),
            tex_original: None,
            tex_input: None,
            tex_enhanced: None,
            tex_diff: None,
            bench_source: String::new(),
            bench_rows: Vec::new(),
            bench_preview_name: String::new(),
            bench_previews: Vec::new(),
        }
    }

    fn send_process_if_needed(&mut self) {
        if self.in_flight || !self.dirty || self.images.is_empty() {
            return;
        }
        let image_id = self.images[self.selected_idx].id.clone();
        let req = BridgeRequest::Process {
            image_id,
            degradation: self.degradation.clone(),
            method: self.method.clone(),
            gamma: self.gamma,
            clip_limit: self.clip_limit,
            tile_grid: self.tile_grid,
            amount: self.amount,
            exclude_border: self.exclude_border,
        };
        if self.tx.send(req).is_ok() {
            self.dirty = false;
            self.in_flight = true;
        }
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        while let Ok(evt) = self.rx.try_recv() {
            match evt {
                WorkerEvent::ImageList { images, device } => {
                    self.images = images;
                    self.device_label = device;
                    self.selected_idx = 0;
                    self.dirty = true;
                    self.last_error = None;
                }
                WorkerEvent::Processed {
                    elapsed_ms,
                    original_metrics,
                    enhanced_metrics,
                    reference_metrics,
                    original_hist,
                    enhanced_hist,
                    original_img,
                    input_img,
                    enhanced_img,
                    diff_img,
                } => {
                    self.in_flight = false;
                    self.last_error = None;
                    self.elapsed_ms = Some(elapsed_ms);
                    self.original_metrics = Some(original_metrics);
                    self.enhanced_metrics = Some(enhanced_metrics);
                    self.reference_metrics = Some(reference_metrics);
                    self.original_hist = original_hist;
                    self.enhanced_hist = enhanced_hist;
                    let opts = egui::TextureOptions::LINEAR;
                    self.tex_original = Some(ctx.load_texture("original", original_img, opts));
                    self.tex_input = Some(ctx.load_texture("input", input_img, opts));
                    self.tex_enhanced = Some(ctx.load_texture("enhanced", enhanced_img, opts));
                    self.tex_diff = Some(ctx.load_texture("diff", diff_img, opts));
                }
                WorkerEvent::BenchmarkDone {
                    source,
                    device,
                    total_ms,
                    rows,
                    preview_name,
                    previews,
                } => {
                    self.bench_in_flight = false;
                    self.last_error = None;
                    self.bench_source = source;
                    self.device_label = device;
                    self.bench_total_ms = Some(total_ms);
                    self.bench_rows = rows;
                    self.bench_preview_name = preview_name;
                    let opts = egui::TextureOptions::LINEAR;
                    self.bench_previews = previews
                        .into_iter()
                        .map(|(m, img)| {
                            let tex = ctx.load_texture(format!("bench_preview_{m}"), img, opts);
                            (m, tex)
                        })
                        .collect();
                }
                WorkerEvent::Error(msg) => {
                    self.in_flight = false;
                    self.bench_in_flight = false;
                    self.last_error = Some(msg);
                }
            }
        }
    }

    fn method_explanation(&self) -> (&'static str, &'static str) {
        match self.method.as_str() {
            "baseline" => (
                "Baseline (No Enhancement)",
                "Passes the 8-bit grayscale X-ray through unchanged. Use this as the reference point to judge whether other methods actually improve visibility.",
            ),
            "gamma" => (
                "Gamma Correction (Power Law)",
                "Applies output = 255 * (r / 255)^gamma. Values < 1 brighten dark/underexposed scans; values > 1 darken washed-out scans.",
            ),
            "auto_gamma" => (
                "Auto Gamma",
                "Automatically chooses gamma (clamped to [0.4, 2.5]) so the image's mean brightness moves toward mid-gray (0.5).",
            ),
            "hist_eq" => (
                "Global Histogram Equalization (hist_eq)",
                "Spreads the entire image's intensity distribution uniformly from 0 to 255 via a cumulative distribution LUT. Maximizes global contrast but can amplify noise.",
            ),
            "clahe" => (
                "CLAHE (Adaptive Local Contrast)",
                "Equalizes histograms inside local tiles (default 8x8) and clips tall bins (default 2.0) to cap noise amplification, then blends tiles bilinearly.",
            ),
            "clahe_sharpen" => (
                "CLAHE + Unsharp Mask (clahe_sharpen)",
                "Applies CLAHE and then adds a scaled high-frequency detail layer (enhanced - 3x3 Gaussian blur) controlled by the 'Amount' slider.",
            ),
            _ => ("Enhancement Method", ""),
        }
    }

    fn draw_histogram(&self, ui: &mut egui::Ui) {
        if self.original_hist.is_empty() || self.enhanced_hist.is_empty() {
            return;
        }
        let desired = egui::vec2(ui.available_width().max(260.0), 130.0);
        let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, 4.0, egui::Color32::from_gray(24));
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(60)),
            egui::StrokeKind::Inside,
        );

        let max_val = self
            .original_hist
            .iter()
            .chain(self.enhanced_hist.iter())
            .copied()
            .fold(0.0001_f32, f32::max);

        let bins = self.original_hist.len() as f32;
        let inner = rect.shrink(6.0);
        let bar_w = inner.width() / bins;

        let orig_col = egui::Color32::from_rgba_unmultiplied(70, 145, 255, 130);
        let enh_col = egui::Color32::from_rgba_unmultiplied(60, 215, 120, 145);

        for (i, (&o, &e)) in self
            .original_hist
            .iter()
            .zip(self.enhanced_hist.iter())
            .enumerate()
        {
            let x0 = inner.left() + i as f32 * bar_w;
            let x1 = x0 + (bar_w - 1.0).max(1.0);

            let oh = (o / max_val) * inner.height();
            let o_rect = egui::Rect::from_min_max(
                egui::pos2(x0, inner.bottom() - oh),
                egui::pos2(x1, inner.bottom()),
            );
            painter.rect_filled(o_rect, 0.0, orig_col);

            let eh = (e / max_val) * inner.height();
            let e_rect = egui::Rect::from_min_max(
                egui::pos2(x0, inner.bottom() - eh),
                egui::pos2(x1, inner.bottom()),
            );
            painter.rect_filled(e_rect, 0.0, enh_col);
        }

        ui.horizontal(|ui| {
            ui.colored_label(egui::Color32::from_rgb(90, 165, 255), "■ Original");
            ui.colored_label(egui::Color32::from_rgb(70, 220, 130), "■ Enhanced");
            ui.label(if self.exclude_border {
                "(Foreground 0–255 intensity distribution)"
            } else {
                "(Full-image 0–255 intensity distribution)"
            });
        });
    }
}

impl eframe::App for XrayApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_events(ctx);
        self.send_process_if_needed();

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Chest X-Ray Enhancement Explorer");
                ui.separator();
                ui.selectable_value(&mut self.active_tab, ActiveTab::Compare, "Interactive Compare");
                ui.selectable_value(&mut self.active_tab, ActiveTab::Benchmark, "Dataset Benchmark");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.in_flight || self.bench_in_flight {
                        ui.spinner();
                        ui.label("Processing...");
                    } else if let Some(ms) = self.elapsed_ms {
                        ui.label(format!("Last run: {:.1} ms", ms));
                    }
                });
            });
        });

        egui::SidePanel::left("controls")
            .min_width(270.0)
            .max_width(320.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Controls");
                    ui.add_space(4.0);

                    ui.label("X-Ray Sample:");
                    if !self.images.is_empty() {
                        let cur = &self.images[self.selected_idx];
                        let selected_text = format!("{} [{}]", cur.name, cur.label);
                        egui::ComboBox::from_id_salt("img_combo")
                            .width(245.0)
                            .selected_text(selected_text)
                            .show_ui(ui, |ui| {
                                for (i, entry) in self.images.iter().enumerate() {
                                    let text = format!(
                                        "{} [{} | {}]",
                                        entry.name, entry.label, entry.source
                                    );
                                    if ui.selectable_value(&mut self.selected_idx, i, text).changed() {
                                        self.dirty = true;
                                    }
                                }
                            });

                        ui.horizontal(|ui| {
                            if ui.button("◀ Prev").clicked() {
                                self.selected_idx = if self.selected_idx == 0 {
                                    self.images.len() - 1
                                } else {
                                    self.selected_idx - 1
                                };
                                self.dirty = true;
                            }
                            if ui.button("Next ▶").clicked() {
                                self.selected_idx = (self.selected_idx + 1) % self.images.len();
                                self.dirty = true;
                            }
                            let cur = &self.images[self.selected_idx];
                            let badge_color = if cur.label == "abnormal" {
                                egui::Color32::from_rgb(235, 120, 90)
                            } else {
                                egui::Color32::from_rgb(90, 200, 140)
                            };
                            ui.colored_label(badge_color, cur.label.to_uppercase());
                        });
                    } else {
                        ui.label("Loading image list...");
                    }

                    ui.separator();

                    ui.label("Simulate Exposure Degradation:");
                    let degradations = [
                        ("none", "None (Original X-Ray)"),
                        ("dark", "Dark (Underexposed)"),
                        ("bright", "Bright (Overexposed)"),
                        ("low_contrast", "Low Contrast (Washed Out)"),
                        ("hazy_noisy", "Hazy + Noisy"),
                    ];
                    egui::ComboBox::from_id_salt("deg_combo")
                        .width(245.0)
                        .selected_text(
                            degradations
                                .iter()
                                .find(|(k, _)| *k == self.degradation)
                                .map(|(_, v)| *v)
                                .unwrap_or("None"),
                        )
                        .show_ui(ui, |ui| {
                            for (key, label) in degradations {
                                if ui
                                    .selectable_value(&mut self.degradation, key.to_string(), label)
                                    .changed()
                                {
                                    self.dirty = true;
                                }
                            }
                        });

                    ui.separator();

                    ui.label("Enhancement Method:");
                    let methods = [
                        ("baseline", "Baseline (No-op)"),
                        ("gamma", "Gamma Correction"),
                        ("auto_gamma", "Auto Gamma"),
                        ("hist_eq", "Histogram Equalization (hist_eq)"),
                        ("clahe", "CLAHE (Local Contrast)"),
                        ("clahe_sharpen", "CLAHE + Sharpen"),
                    ];
                    for (key, label) in methods {
                        if ui
                            .radio_value(&mut self.method, key.to_string(), label)
                            .changed()
                        {
                            self.dirty = true;
                        }
                    }

                    ui.add_space(6.0);

                    if self.method == "gamma" {
                        if ui
                            .add(egui::Slider::new(&mut self.gamma, 0.3..=2.5).text("Gamma"))
                            .changed()
                        {
                            self.dirty = true;
                        }
                    } else if self.method == "clahe" || self.method == "clahe_sharpen" {
                        if ui
                            .add(
                                egui::Slider::new(&mut self.clip_limit, 0.5..=10.0)
                                    .text("Clip Limit"),
                            )
                            .changed()
                        {
                            self.dirty = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut self.tile_grid, 2..=16).text("Tile Grid"))
                            .changed()
                        {
                            self.dirty = true;
                        }
                        if self.method == "clahe_sharpen" {
                            if ui
                                .add(egui::Slider::new(&mut self.amount, 0.0..=2.5).text("Amount"))
                                .changed()
                            {
                                self.dirty = true;
                            }
                        }
                    }

                    if ui.button("Reset Parameters").clicked() {
                        self.gamma = 1.5;
                        self.clip_limit = 2.0;
                        self.tile_grid = 8;
                        self.amount = 1.0;
                        self.dirty = true;
                    }

                    ui.separator();

                    if ui
                        .checkbox(&mut self.exclude_border, "Exclude Border in Histogram")
                        .changed()
                    {
                        self.dirty = true;
                    }
                    ui.checkbox(&mut self.show_diff, "Show Difference Heatmap (3x)");

                    ui.separator();

                    let (title, body) = self.method_explanation();
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.strong(title);
                        ui.add_space(3.0);
                        ui.label(body);
                    });

                    if let Some(err) = &self.last_error {
                        ui.add_space(6.0);
                        ui.colored_label(egui::Color32::LIGHT_RED, format!("Error: {err}"));
                    }
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Compare => self.draw_compare_tab(ui),
            ActiveTab::Benchmark => self.draw_benchmark_tab(ui),
        });
    }
}

impl XrayApp {
    fn draw_compare_tab(&self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let mut panels: Vec<(&str, &egui::TextureHandle)> = Vec::new();
            if let Some(t) = &self.tex_original {
                panels.push(("Original", t));
            }
            if self.degradation != "none" {
                if let Some(t) = &self.tex_input {
                    panels.push(("Degraded Input", t));
                }
            }
            if let Some(t) = &self.tex_enhanced {
                panels.push(("Enhanced", t));
            }
            if self.show_diff {
                if let Some(t) = &self.tex_diff {
                    panels.push(("Difference Map (3x)", t));
                }
            }

            if !panels.is_empty() {
                let count = panels.len() as f32;
                let side = ((ui.available_width() - 18.0 * count) / count).clamp(180.0, 420.0);
                ui.horizontal(|ui| {
                    for (title, tex) in panels {
                        ui.vertical(|ui| {
                            ui.strong(title);
                            ui.image((tex.id(), egui::vec2(side, side)));
                        });
                    }
                });
            }

            ui.add_space(10.0);
            ui.separator();

            if let (Some(orig), Some(enh), Some(ref_m)) = (
                &self.original_metrics,
                &self.enhanced_metrics,
                &self.reference_metrics,
            ) {
                ui.heading("Quantitative Comparison (Canonical Project Metrics)");
                ui.add_space(4.0);

                egui::Grid::new("metrics_grid")
                    .striped(true)
                    .spacing([18.0, 6.0])
                    .show(ui, |ui| {
                        ui.strong("Metric");
                        ui.strong("Original");
                        ui.strong("Enhanced");
                        ui.strong("Delta");
                        ui.strong("Interpretation");
                        ui.end_row();

                        metric_row(
                            ui,
                            "Sharpness (Sobel)",
                            orig.sharpness,
                            enh.sharpness,
                            "Mean Sobel gradient magnitude",
                        );
                        metric_row(
                            ui,
                            "RMS Contrast",
                            orig.rms_contrast,
                            enh.rms_contrast,
                            "Standard deviation of pixel brightness",
                        );
                        metric_row(
                            ui,
                            "Dynamic Range (p99-p1)",
                            orig.dynamic_range,
                            enh.dynamic_range,
                            "99th minus 1st percentile brightness",
                        );
                        metric_row(
                            ui,
                            "EME (32x32 blocks)",
                            orig.eme,
                            enh.eme,
                            "Local block contrast measure",
                        );
                        metric_row(
                            ui,
                            "Entropy (bits)",
                            orig.entropy,
                            enh.entropy,
                            "Histogram entropy (0 to 8 bits)",
                        );

                        ui.strong("Brightness Shift");
                        ui.label("0.00");
                        ui.label(format!("{:+.2}", enh.brightness_shift));
                        ui.label("—");
                        ui.label("Mean brightness change vs original");
                        ui.end_row();

                        ui.strong(if self.degradation != "none" {
                            "Recovery PSNR (vs clean)"
                        } else {
                            "PSNR (vs original)"
                        });
                        ui.label("—");
                        ui.label(format!("{:.2} dB", ref_m.psnr));
                        ui.label("—");
                        ui.label("Higher = closer to clean original");
                        ui.end_row();

                        ui.strong(if self.degradation != "none" {
                            "Recovery SSIM (vs clean)"
                        } else {
                            "SSIM (vs original)"
                        });
                        ui.label("1.000");
                        ui.label(format!("{:.3}", ref_m.ssim));
                        ui.label("—");
                        ui.label("Structural similarity (1.0 = identical)");
                        ui.end_row();
                    });

                ui.add_space(10.0);
                ui.heading("Intensity Histogram");
                self.draw_histogram(ui);
            }
        });
    }

    fn draw_benchmark_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Multi-Method Dataset Benchmark");
        ui.label(
            "Runs all registered enhancement methods across N X-rays and aggregates mean scores.",
        );
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.bench_n, 2..=50).text("Images (N)"));
            ui.checkbox(&mut self.use_gpu, "Use GPU (OpenCL)");
            let btn = ui.add_enabled(!self.bench_in_flight, egui::Button::new("Run Benchmark"));
            if btn.clicked() {
                self.bench_in_flight = true;
                let _ = self.tx.send(BridgeRequest::Benchmark {
                    n: self.bench_n,
                    use_gpu: self.use_gpu,
                });
            }
        });
        ui.horizontal(|ui| {
            ui.colored_label(
                egui::Color32::from_rgb(90, 215, 130),
                format!("Compute Device: {}", self.device_label),
            );
            if !self.bench_source.is_empty() {
                ui.separator();
                ui.label(format!("Source: {}", self.bench_source));
            }
            if let Some(ms) = self.bench_total_ms {
                ui.separator();
                ui.label(format!("Total: {:.0} ms", ms));
            }
        });

        ui.add_space(10.0);
        ui.separator();

        if self.bench_rows.is_empty() {
            ui.label("Click 'Run Benchmark' to evaluate all methods.");
            return;
        }

        egui::ScrollArea::both().show(ui, |ui| {
            egui::Grid::new("bench_grid")
                .striped(true)
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    for header in [
                        "Method",
                        "Sharpness",
                        "RMS Contrast",
                        "Dyn Range",
                        "EME",
                        "Entropy",
                        "Bright Shift",
                        "PSNR (dB)",
                        "SSIM",
                        "ms / img",
                    ] {
                        ui.strong(header);
                    }
                    ui.end_row();

                    for row in &self.bench_rows {
                        ui.strong(&row.method);
                        ui.label(format!("{:.1}", row.sharpness));
                        ui.label(format!("{:.1}", row.rms_contrast));
                        ui.label(format!("{:.1}", row.dynamic_range));
                        ui.label(format!("{:.2}", row.eme));
                        ui.label(format!("{:.3}", row.entropy));
                        ui.label(format!("{:+.1}", row.brightness_shift));
                        ui.label(format!("{:.2}", row.psnr));
                        ui.label(format!("{:.3}", row.ssim));
                        ui.label(format!("{:.1}", row.ms));
                        ui.end_row();
                    }
                });

            if !self.bench_previews.is_empty() {
                ui.add_space(14.0);
                ui.separator();
                ui.heading(format!("All-Methods Visual Comparison ({})", self.bench_preview_name));
                ui.add_space(6.0);

                let count = self.bench_previews.len() as f32;
                let side = ((ui.available_width() - 14.0 * count) / count).clamp(135.0, 230.0);
                ui.horizontal(|ui| {
                    for (method_name, tex) in &self.bench_previews {
                        ui.vertical(|ui| {
                            ui.strong(method_name);
                            ui.image((tex.id(), egui::vec2(side, side)));
                            if let Some(row) =
                                self.bench_rows.iter().find(|r| &r.method == method_name)
                            {
                                ui.label(format!(
                                    "sharp {:.1} | EME {:.1}\nSSIM {:.3} | {:.1} ms",
                                    row.sharpness, row.eme, row.ssim, row.ms
                                ));
                            }
                        });
                    }
                });
            }
        });
    }
}

fn metric_row(ui: &mut egui::Ui, name: &str, orig: f64, enh: f64, note: &str) {
    ui.strong(name);
    ui.label(format!("{:.2}", orig));
    ui.label(format!("{:.2}", enh));

    let pct = if orig.abs() > 1e-9 {
        ((enh - orig) / orig) * 100.0
    } else {
        0.0
    };
    let color = if pct.abs() < 0.5 {
        egui::Color32::LIGHT_GRAY
    } else if pct >= 0.0 {
        egui::Color32::from_rgb(90, 215, 130)
    } else {
        egui::Color32::from_rgb(240, 150, 80)
    };
    ui.colored_label(color, format!("{:+.1}%", pct));
    ui.label(note);
    ui.end_row();
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 840.0])
            .with_min_inner_size([920.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Chest X-Ray Enhancement Explorer",
        options,
        Box::new(|cc| Ok(Box::new(XrayApp::new(cc)))),
    )
}
