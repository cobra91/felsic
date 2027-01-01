// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::RunEvent;

const DAEMON_ADDR: &str = "127.0.0.1:8090";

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
        let logo = repo_root.join("assets").join("felsic-logo.png");
        if logo.is_file() {
            cmd.args(["--logo-path", logo.to_str().unwrap_or_default()]);
        }
        let out_dir = repo_root.join("outputs");
        cmd.args(["--output-dir", out_dir.to_str().unwrap_or_default()]);
    }

    maybe_add_klein_defaults(&mut cmd);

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

fn main() {
    let daemon_child: Mutex<Option<Child>> = Mutex::new(spawn_daemon_if_needed());

    let app = tauri::Builder::default()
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
