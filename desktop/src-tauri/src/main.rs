// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{
    Emitter, LogicalSize, Manager, PhysicalPosition, RunEvent, WebviewUrl, WebviewWindowBuilder,
    WindowEvent,
};

const DAEMON_ADDR: &str = "127.0.0.1:8090";
const OVERLAY_LABEL: &str = "duplex-overlay";
const OVERLAY_DEFAULT_W: f64 = 740.0;
const OVERLAY_DEFAULT_H: f64 = 108.0;
const OVERLAY_MAX_JSON_BYTES: usize = 262_144;

struct OverlayState {
    wanted: AtomicBool,
    create_lock: tauri::async_runtime::Mutex<()>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            wanted: AtomicBool::new(false),
            create_lock: tauri::async_runtime::Mutex::new(()),
        }
    }
}

fn clamp_overlay_dim(val: Option<f64>, default: f64, min: f64, max: f64) -> f64 {
    val.filter(|v| v.is_finite())
        .unwrap_or(default)
        .clamp(min, max)
}

fn resize_overlay_window(win: &tauri::WebviewWindow, w: f64, h: f64) {
    #[cfg(target_os = "linux")]
    {
        // GTK3 ignores gtk_window_resize() on non-resizable windows
        let _ = win.set_resizable(true);
        let _ = win.set_size(LogicalSize::new(w, h));
        let _ = win.set_resizable(false);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = win.set_size(LogicalSize::new(w, h));
    }
}

fn position_overlay_top_center(app: &tauri::AppHandle, win: &tauri::WebviewWindow, logical_w: f64) {
    if let Ok(Some(mon)) = app.primary_monitor() {
        let raw_scale = mon.scale_factor();
        let scale = if raw_scale.is_finite() && raw_scale > 0.0 {
            raw_scale
        } else {
            1.0
        };
        let mon_pos = mon.position();
        let mon_size = mon.size();
        let phys_w = (logical_w * scale).round() as i32;
        let margin_x = (16.0 * scale).round() as i32;
        let margin_y = (14.0 * scale).round() as i32;
        let x = mon_pos.x + ((mon_size.width as i32 - phys_w) / 2).max(margin_x);
        let y = mon_pos.y + margin_y;
        let _ = win.set_position(PhysicalPosition::new(x, y));
    }
}

fn ensure_overlay_window(
    app: &tauri::AppHandle,
    width: f64,
    height: f64,
) -> Option<tauri::WebviewWindow> {
    if let Some(existing) = app.get_webview_window(OVERLAY_LABEL) {
        return Some(existing);
    }
    let w = clamp_overlay_dim(Some(width), OVERLAY_DEFAULT_W, 200.0, 840.0);
    let h = clamp_overlay_dim(Some(height), OVERLAY_DEFAULT_H, 52.0, 340.0);
    let win = WebviewWindowBuilder::new(
        app,
        OVERLAY_LABEL,
        WebviewUrl::App("index.html?overlay=1".into()),
    )
    .title("Felsic Live Overlay")
    .background_color(tauri::window::Color(0x0c, 0x0e, 0x11, 255))
    .inner_size(w, h)
    .resizable(false)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .focused(false)
    .visible(false)
    .build()
    .ok()?;
    position_overlay_top_center(app, &win, w);
    Some(win)
}

#[tauri::command]
async fn duplex_overlay_show(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    state: tauri::State<'_, OverlayState>,
    state_json: String,
    width: Option<f64>,
    height: Option<f64>,
) -> Result<(), String> {
    if webview.label() != "main" {
        return Err("unauthorized_window".to_string());
    }
    if state_json.len() > OVERLAY_MAX_JSON_BYTES {
        return Err("payload_too_large".to_string());
    }
    let w = clamp_overlay_dim(width, OVERLAY_DEFAULT_W, 200.0, 840.0);
    let h = clamp_overlay_dim(height, OVERLAY_DEFAULT_H, 52.0, 340.0);
    state.wanted.store(true, Ordering::SeqCst);
    let _guard = state.create_lock.lock().await;
    if !state.wanted.load(Ordering::SeqCst) {
        return Ok(());
    }
    let win = ensure_overlay_window(&app, w, h).ok_or_else(|| "overlay_create_failed".to_string())?;
    if !state.wanted.load(Ordering::SeqCst) {
        let _ = win.hide();
        return Ok(());
    }
    resize_overlay_window(&win, w, h);
    let _ = win.set_always_on_top(true);
    let _ = win.show();
    let _ = app.emit_to(OVERLAY_LABEL, "duplex:state", state_json);
    Ok(())
}

#[tauri::command]
fn duplex_overlay_sync(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    state_json: String,
    width: Option<f64>,
    height: Option<f64>,
) -> Result<(), String> {
    if webview.label() != "main" {
        return Err("unauthorized_window".to_string());
    }
    if state_json.len() > OVERLAY_MAX_JSON_BYTES {
        return Err("payload_too_large".to_string());
    }
    if let Some(win) = app.get_webview_window(OVERLAY_LABEL) {
        if let (Some(rw), Some(rh)) = (width, height) {
            if rw.is_finite() && rh.is_finite() {
                resize_overlay_window(
                    &win,
                    rw.clamp(200.0, 840.0),
                    rh.clamp(52.0, 340.0),
                );
            }
        }
        let _ = app.emit_to(OVERLAY_LABEL, "duplex:state", state_json);
    }
    Ok(())
}

#[tauri::command]
fn duplex_overlay_hide(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    state: tauri::State<'_, OverlayState>,
) -> Result<(), String> {
    if webview.label() != "main" {
        return Err("unauthorized_window".to_string());
    }
    state.wanted.store(false, Ordering::SeqCst);
    if let Some(win) = app.get_webview_window(OVERLAY_LABEL) {
        let _ = win.hide();
    }
    Ok(())
}

#[tauri::command]
fn duplex_overlay_action(
    webview: tauri::Webview,
    app: tauri::AppHandle,
    action: String,
) -> Result<(), String> {
    if webview.label() != OVERLAY_LABEL {
        return Err("unauthorized_window".to_string());
    }
    if !matches!(
        action.as_str(),
        "overlay_ready"
            | "mute"
            | "cam"
            | "interrupt"
            | "preview"
            | "stop_share"
            | "focus_studio"
            | "end"
            | "collapse"
    ) {
        return Err("invalid_action".to_string());
    }
    if action == "focus_studio" {
        if let Some(main_win) = app.get_webview_window("main") {
            let _ = main_win.unminimize();
            let _ = main_win.show();
            let _ = main_win.set_focus();
        }
    }
    let _ = app.emit_to("main", "duplex:action", action);
    Ok(())
}

fn daemon_is_listening() -> bool {
    if let Ok(mut addrs) = DAEMON_ADDR.to_socket_addrs() {
        if let Some(addr) = addrs.next() {
            return TcpStream::connect_timeout(&addr, Duration::from_millis(180)).is_ok();
        }
    }
    false
}

fn find_daemon_binary() -> Option<PathBuf> {
    let bin_name = if cfg!(windows) { "felsicd.exe" } else { "felsicd" };
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Next to Felsic Studio binary (bundled release layout)
            candidates.push(dir.join(bin_name));
            // Prefer build-strata (in-process Strata enabled) when available, then standard build/
            candidates.push(dir.join("..").join("..").join("..").join("..").join("build-strata").join("Release").join(bin_name));
            candidates.push(dir.join("..").join("..").join("..").join("..").join("build-strata").join(bin_name));
            // Dev/build layout inside repo: desktop/src-tauri/target/release/ -> ../../../../build/Release/
            candidates.push(dir.join("..").join("..").join("..").join("..").join("build").join("Release").join(bin_name));
            candidates.push(dir.join("..").join("..").join("..").join("..").join("build").join(bin_name));
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("build-strata").join("Release").join(bin_name));
        candidates.push(cwd.join("build-strata").join(bin_name));
        candidates.push(cwd.join("build").join("Release").join(bin_name));
        candidates.push(cwd.join("build").join(bin_name));
        candidates.push(cwd.join("..").join("build-strata").join("Release").join(bin_name));
        candidates.push(cwd.join("..").join("build-strata").join(bin_name));
        candidates.push(cwd.join("..").join("build").join("Release").join(bin_name));
        candidates.push(cwd.join("..").join("build").join(bin_name));
    }

    candidates.into_iter().find(|p| p.is_file())
}

fn maybe_add_klein_defaults(cmd: &mut Command) {
    if let (Ok(dit), Ok(te), Ok(vae)) = (
        std::env::var("FELSIC_KLEIN_DIT"),
        std::env::var("FELSIC_KLEIN_TE"),
        std::env::var("FELSIC_KLEIN_VAE"),
    ) {
        if !dit.is_empty() && !te.is_empty() && !vae.is_empty() {
            cmd.args(["--klein-dit", &dit, "--klein-te", &te, "--klein-vae", &vae]);
        }
    } else if cfg!(windows) {
        let dit = Path::new(r"C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf");
        let te = Path::new(r"C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf");
        let vae = Path::new(r"C:\Dev\router\sd_models\vae\ae.safetensors");
        if dit.is_file() && te.is_file() && vae.is_file() {
            cmd.args([
                "--klein-dit", dit.to_str().unwrap_or_default(),
                "--klein-te", te.to_str().unwrap_or_default(),
                "--klein-vae", vae.to_str().unwrap_or_default(),
            ]);
        }
    }
    if let Ok(strata_url) = std::env::var("FELSIC_STRATA_URL") {
        if !strata_url.is_empty() {
            cmd.args(["--strata-url", &strata_url]);
        }
    }
    if let Ok(strata_key) = std::env::var("FELSIC_STRATA_API_KEY") {
        if !strata_key.is_empty() {
            cmd.env("FELSIC_STRATA_API_KEY", &strata_key);
        }
    }
    if let Ok(duplex_url) = std::env::var("FELSIC_DUPLEX_URL") {
        if !duplex_url.is_empty() {
            cmd.args(["--duplex-url", &duplex_url]);
        }
    }
    if let Ok(endpoint) = std::env::var("FELSIC_ENDPOINT") {
        if !endpoint.is_empty() {
            cmd.args(["--endpoint", &endpoint]);
        }
    }
}

fn maybe_add_h3_defaults(cmd: &mut Command) {
    let te = std::env::var("FELSIC_H3_TE").ok().filter(|s| !s.is_empty()).or_else(|| {
        if cfg!(windows) {
            let p = Path::new(r"C:\Dev\router\sd_models\text_encoders\Qwen3-VL-32B-Ultra-Heretic-H3-L0-49-IQ2_XXS.gguf");
            if p.is_file() { return p.to_str().map(|s| s.to_string()); }
        }
        None
    });
    let img_dit = std::env::var("FELSIC_H3_IMG_DIT").ok().filter(|s| !s.is_empty()).or_else(|| {
        if cfg!(windows) {
            let p = Path::new(r"C:\Dev\router\sd_models\diffusion_models\minimax_h3_image_pruned-UD-Q2_K_XL.gguf");
            if p.is_file() { return p.to_str().map(|s| s.to_string()); }
        }
        None
    });
    let img_vae = std::env::var("FELSIC_H3_IMG_VAE").ok().filter(|s| !s.is_empty()).or_else(|| {
        if cfg!(windows) {
            let p = Path::new(r"C:\Dev\router\sd_models\vae\minimax_h3_image_vae_fp16.safetensors");
            if p.is_file() { return p.to_str().map(|s| s.to_string()); }
        }
        None
    });
    let vid_dit = std::env::var("FELSIC_H3_VID_DIT").ok().filter(|s| !s.is_empty()).or_else(|| {
        if cfg!(windows) {
            let p = Path::new(r"C:\Dev\router\sd_models\diffusion_models\minimax_h3_fl2va_turbo_8step_v1.0-Q4_K_M.gguf");
            if p.is_file() { return p.to_str().map(|s| s.to_string()); }
        }
        None
    });
    let vid_vae = std::env::var("FELSIC_H3_VID_VAE").ok().filter(|s| !s.is_empty()).or_else(|| {
        if cfg!(windows) {
            let p = Path::new(r"C:\Dev\router\sd_models\vae\minimax_h3_video_vae_fp16.safetensors");
            if p.is_file() { return p.to_str().map(|s| s.to_string()); }
        }
        None
    });
    let audio_vae = std::env::var("FELSIC_H3_AUDIO_VAE").ok().filter(|s| !s.is_empty()).or_else(|| {
        if cfg!(windows) {
            let p = Path::new(r"C:\Dev\router\sd_models\vae\minimax_h3_audio_vae_fp32.safetensors");
            if p.is_file() { return p.to_str().map(|s| s.to_string()); }
        }
        None
    });

    if let Some(te_p) = te.as_deref() {
        if Path::new(te_p).is_file() {
            cmd.args(["--h3-te", te_p]);
        }
    }
    if let (Some(d), Some(v)) = (img_dit.as_deref(), img_vae.as_deref()) {
        if Path::new(d).is_file() && Path::new(v).is_file() {
            cmd.args(["--h3-img-dit", d, "--h3-img-vae", v]);
        }
    }
    if let (Some(d), Some(v)) = (vid_dit.as_deref(), vid_vae.as_deref()) {
        if Path::new(d).is_file() && Path::new(v).is_file() {
            cmd.args(["--h3-vid-dit", d, "--h3-vid-vae", v]);
        }
    }
    if let Some(a) = audio_vae.as_deref() {
        if Path::new(a).is_file() {
            cmd.args(["--h3-audio-vae", a]);
        }
    }
    if let Ok(ff) = std::env::var("FELSIC_FFMPEG") {
        if !ff.is_empty() {
            cmd.args(["--ffmpeg", &ff]);
        }
    }
}

fn spawn_daemon_if_needed() -> Option<Child> {
    if daemon_is_listening() {
        return None;
    }

    let bin = find_daemon_binary()?;
    let mut cmd = Command::new(&bin);
    cmd.args(["--serve", "--host", "127.0.0.1", "--port", "8090", "--mode", "cross"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    if let Some(repo_root) = bin.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
        if repo_root.join("third_party").join("strata").is_dir()
            || repo_root.join("assets").join("felsic-logo.png").is_file()
        {
            cmd.current_dir(repo_root);
        }
        let logo = repo_root.join("assets").join("felsic-logo.png");
        if logo.is_file() {
            cmd.args(["--logo-path", logo.to_str().unwrap_or_default()]);
        }
        let out_dir = repo_root.join("outputs");
        cmd.args(["--output-dir", out_dir.to_str().unwrap_or_default()]);
    }

    maybe_add_klein_defaults(&mut cmd);
    maybe_add_h3_defaults(&mut cmd);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd.spawn().ok()?;
    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline {
        if daemon_is_listening() {
            break;
        }
        std::thread::sleep(Duration::from_millis(120));
    }
    Some(child)
}

fn read_local_remote_token() -> Option<String> {
    let path = {
        #[cfg(windows)]
        {
            std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty() && p.is_absolute())
                .map(|d| d.join("Felsic").join("remote_token.txt"))
        }
        #[cfg(not(windows))]
        {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty() && p.is_absolute())
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(PathBuf::from)
                        .filter(|p| !p.as_os_str().is_empty() && p.is_absolute())
                        .map(|h| h.join(".local").join("share"))
                })
                .map(|d| d.join("felsic").join("remote_token.txt"))
        }
    }?;
    let meta = std::fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() > 1024 {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    let tok = raw.trim().to_string();
    if tok.is_empty() || tok.len() > 256 {
        return None;
    }
    if !tok.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'+' | b'/' | b'=')) {
        return None;
    }
    Some(tok)
}

fn main() {
    let daemon_child: Mutex<Option<Child>> = Mutex::new(spawn_daemon_if_needed());

    let app = tauri::Builder::default()
        .manage(OverlayState::default())
        .invoke_handler(tauri::generate_handler![
            duplex_overlay_show,
            duplex_overlay_sync,
            duplex_overlay_hide,
            duplex_overlay_action
        ])
        .on_window_event(|window, event| {
            if window.label() == "main" {
                if let WindowEvent::CloseRequested { .. } | WindowEvent::Destroyed = event {
                    if let Some(ov) = window.app_handle().get_webview_window(OVERLAY_LABEL) {
                        let _ = ov.destroy();
                    }
                }
            } else if window.label() == OVERLAY_LABEL {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    if let Some(st) = window.app_handle().try_state::<OverlayState>() {
                        st.wanted.store(false, Ordering::SeqCst);
                    }
                    let _ = window.hide();
                    let _ = window
                        .app_handle()
                        .emit_to("main", "duplex:action", "overlay_closed");
                }
            }
        })
        .on_page_load(|webview, _payload| {
            if webview.label() != "main" {
                return;
            }
            if let Some(tok) = read_local_remote_token() {
                let js = format!(
                    "try{{localStorage.setItem('felsic_studio_api_token_v1','{tok}');if(typeof apiToken!=='undefined'){{apiToken='{tok}';const ov=document.getElementById('authOverlay');if(ov)ov.classList.add('hidden');const ae=document.getElementById('authErr');if(ae)ae.classList.add('hidden');if(typeof refreshGpus==='function')refreshGpus();if(typeof refreshModels==='function')refreshModels();}}}}catch(e){{}}"
                );
                let _ = webview.eval(&js);
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Felsic Studio");

    app.run(move |_app_handle, event| {
        if let RunEvent::Exit = event {
            if let Ok(mut guard) = daemon_child.lock() {
                if let Some(mut child) = guard.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
    });
}
