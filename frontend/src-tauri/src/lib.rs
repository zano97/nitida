use std::sync::Mutex;

use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// Holds the running Python backend so we can terminate it when the app exits.
#[derive(Default)]
struct Backend(Mutex<Option<CommandChild>>);

/// Spawn the bundled Python backend (`nitida-backend` sidecar) on a fixed
/// loopback port and keep its handle for clean shutdown. The frontend talks to
/// it at http://127.0.0.1:8000/api (see src/api/client.ts).
fn start_backend(app: &tauri::AppHandle) {
    // Pass the sidecar's BASENAME only (not the `binaries/` externalBin path):
    // Tauri bundles it next to the main exe as Contents/MacOS/nitida-backend, and
    // the resolver joins this string to that dir. Using "binaries/nitida-backend"
    // made it look for MacOS/binaries/nitida-backend → "No such file (os error 2)".
    let sidecar = match app.shell().sidecar("nitida-backend") {
        Ok(cmd) => cmd
            .env("SPECTRA_BUNDLED", "1")
            .env("NITIDA_HOST", "127.0.0.1")
            .env("NITIDA_PORT", "8000"),
        Err(e) => {
            eprintln!("[nitida] could not resolve backend sidecar: {e}");
            return;
        }
    };

    match sidecar.spawn() {
        Ok((mut rx, child)) => {
            app.state::<Backend>().0.lock().unwrap().replace(child);
            // Forward the sidecar's stdout/stderr to the app console.
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(line) | CommandEvent::Stderr(line) => {
                            eprint!("[backend] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Terminated(payload) => {
                            eprintln!("[nitida] backend exited: code={:?}", payload.code);
                        }
                        _ => {}
                    }
                }
            });
        }
        Err(e) => eprintln!("[nitida] could not spawn backend sidecar: {e}"),
    }
}

/// Kill the backend sidecar if it is still running.
fn stop_backend(app: &tauri::AppHandle) {
    if let Some(child) = app.state::<Backend>().0.lock().unwrap().take() {
        let _ = child.kill();
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        // Must be the first plugin: focus the existing window instead of
        // booting a second backend if the user relaunches.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }))
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_store::Builder::new().build())
        // Enables relaunch()/exit() from the frontend after an update installs.
        .plugin(tauri_plugin_process::init())
        .manage(Backend::default())
        .setup(|app| {
            // In-app auto-updater (desktop only). The frontend calls check() /
            // downloadAndInstall() via @tauri-apps/plugin-updater.
            #[cfg(desktop)]
            app.handle()
                .plugin(tauri_plugin_updater::Builder::new().build())?;
            start_backend(app.handle());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the Nitida application")
        .run(|app, event| {
            if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
                stop_backend(app);
            }
        });
}
