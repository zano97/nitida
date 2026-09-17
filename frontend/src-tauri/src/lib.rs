use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use tauri::{Manager, RunEvent};

/// Holds the running Python backend so we can terminate it when the app exits.
#[derive(Default)]
struct Backend(Mutex<Option<Child>>);

/// Spawn the bundled Python backend on a fixed loopback port and keep its handle
/// for clean shutdown. The backend is a PyInstaller ONE-DIR bundle shipped as a
/// Tauri `resources` folder at Contents/Resources/nitida-backend/; we launch its
/// inner executable directly with std::process so startup doesn't pay the
/// one-file re-extraction cost (~123 s on macOS) and so we don't depend on the
/// shell plugin's scope. The frontend talks to it at http://127.0.0.1:8000/api
/// (see src/api/client.ts).
fn start_backend(app: &tauri::AppHandle) {
    let resource_dir = match app.path().resource_dir() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[nitida] could not resolve resource dir: {e}");
            return;
        }
    };
    let exe_name = if cfg!(windows) {
        "nitida-backend.exe"
    } else {
        "nitida-backend"
    };
    let backend_exe = resource_dir.join("nitida-backend").join(exe_name);

    // macOS: a downloaded .app is quarantined, and Tauri's bundler only signs
    // code under Contents/{MacOS,Frameworks,...} — NOT Contents/Resources. So the
    // one-dir backend's (unsigned) inner exe + dylibs could be Gatekeeper-blocked
    // when spawned. We're already running (the user approved the .app), so strip
    // the quarantine flag from our own backend folder first (best-effort) — once
    // de-quarantined, an unsigned binary runs without a Gatekeeper prompt.
    #[cfg(target_os = "macos")]
    {
        let backend_dir = resource_dir.join("nitida-backend");
        let _ = Command::new("/usr/bin/xattr")
            .args(["-dr", "com.apple.quarantine"])
            .arg(&backend_dir)
            .status();
    }

    let mut cmd = Command::new(&backend_exe);
    cmd.env("SPECTRA_BUNDLED", "1")
        .env("NITIDA_HOST", "127.0.0.1")
        .env("NITIDA_PORT", "8000")
        // Inherit so the backend's logs surface in a terminal launch and go to
        // the unified log under a Finder launch — never to a pipe we don't drain.
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    // Windows: the PyInstaller backend is a console-subsystem exe. Spawning it
    // from our GUI app (windows_subsystem="windows") makes Windows pop up a
    // console window. CREATE_NO_WINDOW suppresses it. cfg(windows) → macOS/Linux
    // are untouched.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }

    match cmd.spawn() {
        Ok(child) => {
            app.state::<Backend>().0.lock().unwrap().replace(child);
        }
        Err(e) => eprintln!(
            "[nitida] could not spawn backend ({}): {e}",
            backend_exe.display()
        ),
    }
}

/// Kill the backend if it is still running. std::process::Child::kill() takes
/// &mut self, so the handle must be bound mutably.
fn stop_backend(app: &tauri::AppHandle) {
    if let Some(mut child) = app.state::<Backend>().0.lock().unwrap().take() {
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
        // Native save dialog + file write used by every export (src/lib/saveFile.ts).
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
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
