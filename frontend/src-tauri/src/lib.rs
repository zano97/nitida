use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent};

/// Loopback endpoint the backend binds. Keep in sync with the NITIDA_HOST /
/// NITIDA_PORT env vars below and with BASE_URL in src/api/client.ts.
const BACKEND_HOST: &str = "127.0.0.1";
const BACKEND_PORT: u16 = 8000;

/// How long the backend gets to wind down on its own before we force the issue.
const SHUTDOWN_GRACE: Duration = Duration::from_millis(2000);

fn backend_addr() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], BACKEND_PORT))
}

// ─────────────────────────────────────────────────────────────────────────────
// Windows: job object
// ─────────────────────────────────────────────────────────────────────────────
// Killing the backend PID is not enough: map analysis runs a spawn-mode
// multiprocessing.Pool (backend/core/map_analysis.py), so on Windows every
// worker is a separate nitida-backend.exe GRANDCHILD that a TerminateProcess on
// the parent leaves running. Those survivors keep resources\nitida-backend\
// _internal\*.dll memory-mapped, and Windows refuses to overwrite a mapped
// image — which is why the NSIS updater silently failed for the v2.1.4 tester.
//
// A job object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE is the only mechanism
// that covers every exit path: children (and grandchildren) inherit the job,
// and when our last handle to it closes the kernel terminates all of them. We
// never have to run code for that to happen, so it also survives the paths that
// bypass our event loop entirely — tauri-plugin-updater's std::process::exit(0)
// after launching the installer, a panic, and Task Manager's "End task".
#[cfg(windows)]
mod win_job {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// Owns a job-object HANDLE. Stored as isize (not the raw pointer) so the
    /// type stays Send + Sync and can live in Tauri's managed state, and so the
    /// same code compiles whether windows-sys types HANDLE as `*mut c_void`
    /// (0.59) or as `isize` (<= 0.52) — every use goes through an `as _` cast.
    pub struct Job(isize);

    impl Job {
        /// Create the job and arm kill-on-close. Returns None on failure; the
        /// caller must treat that as "no protection", never as a fatal error.
        pub fn create() -> Option<Job> {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if (handle as isize) == 0 {
                    return None;
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const core::ffi::c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    let _ = CloseHandle(handle);
                    return None;
                }
                Some(Job(handle as isize))
            }
        }

        /// Put `child` (and everything it spawns from here on) into the job.
        pub fn assign(&self, child: &Child) -> bool {
            unsafe { AssignProcessToJobObject(self.0 as _, child.as_raw_handle() as _) != 0 }
        }

        /// Kill every process in the job right now.
        pub fn terminate(&self) {
            unsafe {
                let _ = TerminateJobObject(self.0 as _, 0);
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // Closing the last handle is what triggers KILL_ON_JOB_CLOSE, so
            // this is also the backstop for every exit path that never calls
            // terminate() — the kernel closes our handles when we die.
            unsafe {
                let _ = CloseHandle(self.0 as _);
            }
        }
    }
}

/// Holds the running Python backend so we can terminate it — and everything it
/// spawned — when the app exits.
#[derive(Default)]
struct Backend {
    child: Mutex<Option<Child>>,
    /// Windows only: the job that owns the whole backend process tree.
    #[cfg(windows)]
    job: Mutex<Option<win_job::Job>>,
    /// Set when we refused to start a backend because :8000 was taken by
    /// something that is not ours to kill. Read by the `backend_status` command.
    conflict: Mutex<Option<String>>,
}

/// Apply the platform flags the backend child needs. Shared with the tests so
/// they exercise the same spawn configuration the app uses.
fn configure_backend_process(cmd: &mut Command) {
    // Windows: the PyInstaller backend is a console-subsystem exe. Spawning it
    // from our GUI app (windows_subsystem="windows") makes Windows pop up a
    // console window. CREATE_NO_WINDOW suppresses it.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    // POSIX counterpart of the job object: make the backend a process-group
    // leader so one killpg() takes its Pool workers with it. Side effect: a
    // Ctrl-C in a terminal launch no longer reaches the backend (it is no
    // longer in the terminal's group) — stop_backend_tree covers that.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Stale-port detection
// ─────────────────────────────────────────────────────────────────────────────

/// Who, if anyone, is already listening on the backend port.
enum PortOwner {
    Free,
    /// A bundled Nitida backend. single_instance guarantees no second Nitida UI
    /// is running, so this can only be an orphan from a previous session.
    Orphan,
    /// Something else — another app, or a developer's `./run.sh` backend. Not
    /// ours to kill, and not ours to talk to either.
    Foreign(String),
}

/// One-shot HTTP/1.1 exchange on loopback. Deliberately hand-rolled: the only
/// request Rust ever makes is GET /api/health against our own server, which
/// isn't worth an HTTP client crate (and the updater's reqwest is not a
/// dependency we control).
fn loopback_get(path: &str, timeout: Duration) -> Option<String> {
    let mut stream = TcpStream::connect_timeout(&backend_addr(), timeout).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {BACKEND_HOST}:{BACKEND_PORT}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    // Ignore the result: on a read timeout we still want whatever arrived.
    let _ = stream.take(8 * 1024).read_to_end(&mut buf);
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn probe_port() -> PortOwner {
    // A failed connect means nothing is listening — the normal case.
    if TcpStream::connect_timeout(&backend_addr(), Duration::from_millis(250)).is_err() {
        return PortOwner::Free;
    }
    let body = match loopback_get("/api/health", Duration::from_millis(1500)) {
        Some(b) => b.chars().filter(|c| !c.is_whitespace()).collect::<String>(),
        None => return PortOwner::Foreign("port busy, no HTTP response".into()),
    };
    // /api/health answers {"status":"ok","app":"Nitida","version":…,"bundled":…}.
    // `bundled` is what separates one of our shipped backends from a developer's
    // `./run.sh` server — we must never kill the latter.
    if body.contains("\"app\":\"Nitida\"") {
        if body.contains("\"bundled\":true") {
            PortOwner::Orphan
        } else {
            PortOwner::Foreign("a development Nitida backend (SPECTRA_BUNDLED unset)".into())
        }
    } else {
        PortOwner::Foreign("an unrelated service".into())
    }
}

fn port_free_within(deadline: Duration) -> bool {
    let until = Instant::now() + deadline;
    loop {
        if TcpStream::connect_timeout(&backend_addr(), Duration::from_millis(200)).is_err() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Kill an orphaned backend family left behind by a previous session so the new
/// UI cannot end up talking to the OLD backend (which makes every shipped fix
/// look absent). Only ever called once probe_port() has identified the listener
/// as one of our own bundled backends. Kill by image name on purpose: the
/// orphan's Pool workers do not hold the port but must go too.
fn reclaim_stale_backend() -> bool {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/F", "/T", "/IM", "nitida-backend.exe"]);
        configure_backend_process(&mut cmd); // CREATE_NO_WINDOW — no console flash
        let _ = cmd.status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("/usr/bin/pkill")
            .args(["-f", "nitida-backend"])
            .status();
    }
    port_free_within(Duration::from_secs(5))
}

// ─────────────────────────────────────────────────────────────────────────────
// Spawn / terminate
// ─────────────────────────────────────────────────────────────────────────────

/// Spawn the bundled Python backend on a fixed loopback port and keep its handle
/// for clean shutdown. The backend is a PyInstaller ONE-DIR bundle shipped as a
/// Tauri `resources` folder at Contents/Resources/nitida-backend/; we launch its
/// inner executable directly with std::process so startup doesn't pay the
/// one-file re-extraction cost (~123 s on macOS) and so we don't depend on the
/// shell plugin's scope. The frontend talks to it at http://127.0.0.1:8000/api
/// (see src/api/client.ts).
fn start_backend(app: &tauri::AppHandle) {
    // Before anything else: is :8000 already taken? If it is and we spawn
    // anyway, our backend dies with "address already in use" and the UI happily
    // talks to whatever is there instead.
    match probe_port() {
        PortOwner::Free => {}
        PortOwner::Orphan => {
            eprintln!("[nitida] a stale nitida-backend still owns :8000 — reclaiming it");
            if !reclaim_stale_backend() {
                let msg = "A previous Nitida backend is still running and could not be stopped. \
                           Quit it from the Task Manager / Activity Monitor and restart Nitida."
                    .to_string();
                eprintln!("[nitida] {msg}");
                *app.state::<Backend>().conflict.lock().unwrap() = Some(msg);
                return;
            }
        }
        PortOwner::Foreign(what) => {
            // Never kill it, never silently use it.
            let msg = format!(
                "Port {BACKEND_PORT} is in use by {what}. Nitida did not start its backend; \
                 free the port and restart the app."
            );
            eprintln!("[nitida] {msg}");
            *app.state::<Backend>().conflict.lock().unwrap() = Some(msg);
            return;
        }
    }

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
        .env("NITIDA_HOST", BACKEND_HOST)
        .env("NITIDA_PORT", BACKEND_PORT.to_string())
        // Lets the backend notice by itself that we died (backend/parent_watchdog.py).
        // Its absence is what keeps a developer's `./run.sh` server unarmed.
        .env("NITIDA_PARENT_PID", std::process::id().to_string())
        // Inherit so the backend's logs surface in a terminal launch and go to
        // the unified log under a Finder launch — never to a pipe we don't drain.
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    configure_backend_process(&mut cmd);

    // Create the job BEFORE spawning so the window in which the child exists
    // unjobbed is microseconds wide — Python needs seconds to reach the point
    // where it could fork a Pool worker.
    #[cfg(windows)]
    let job = win_job::Job::create();

    match cmd.spawn() {
        Ok(child) => {
            #[cfg(windows)]
            {
                // Keep the job ONLY if the child actually landed in it. An
                // unassigned job is an EMPTY job: TerminateJobObject would kill
                // nothing, and because terminate_tree would still see Some(job)
                // it would look like the tree had been dealt with. Assignment
                // can genuinely fail (ERROR_ACCESS_DENIED, or a non-nestable
                // job imposed by an EDR/sandbox host), so drop the job there and
                // fall back to killing the process we spawned — the v2.1.4
                // behaviour, which is worse than the job but far better than
                // nothing.
                let job = match job {
                    Some(j) if j.assign(&child) => Some(j),
                    Some(_) => {
                        eprintln!(
                            "[nitida] could not assign the backend to the job object — \
                             falling back to killing the backend process directly; \
                             orphaned workers are possible"
                        );
                        None
                    }
                    None => {
                        eprintln!("[nitida] could not create the backend job object");
                        None
                    }
                };
                *app.state::<Backend>().job.lock().unwrap() = job;
            }
            app.state::<Backend>().child.lock().unwrap().replace(child);
        }
        Err(e) => eprintln!(
            "[nitida] could not spawn backend ({}): {e}",
            backend_exe.display()
        ),
    }
}

/// Kill the backend and every process it spawned, giving it `grace` to stop on
/// its own first. POSIX: signal the whole process group (the backend is its own
/// group leader, see configure_backend_process).
#[cfg(unix)]
fn terminate_tree(child: &mut Child, grace: Duration) {
    let pid = child.id() as i32;
    if pid <= 1 {
        return; // never signal group 0 (= our own group) or init
    }
    unsafe {
        libc::kill(-pid, libc::SIGTERM);
    }
    let until = Instant::now() + grace;
    while Instant::now() < until {
        if matches!(child.try_wait(), Ok(Some(_))) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // Unconditional: the backend may well have exited cleanly while leaving its
    // Pool workers behind — they are in the same group, so this is what reaps
    // them. ESRCH when the group is already empty is exactly what we want.
    // (try_wait() above reaps the child, so in theory the PID could be recycled
    // before this line; hitting the wrong process would additionally require the
    // recycled PID to be a process-group leader within those microseconds.)
    unsafe {
        libc::kill(-pid, libc::SIGKILL);
    }
}

/// Windows: TerminateJobObject kills the backend and every descendant at once.
/// `grace` is unused — there is no signal to ask a Windows process politely; the
/// graceful attempt happens one layer up, over HTTP (see useUpdater.ts).
#[cfg(windows)]
fn terminate_tree(child: &mut Child, job: Option<&win_job::Job>, _grace: Duration) {
    if let Some(j) = job {
        j.terminate();
    }
    // Unconditional, like the SIGKILL that ends the POSIX path above. The job is
    // only ever stored when AssignProcessToJobObject succeeded (start_backend),
    // so `None` here means "no job protection at all" and this is the whole
    // kill. And when there IS a job we ignore TerminateJobObject's return value,
    // so this is also the second chance if it failed. Killing an already-dead
    // child just gives an Err we discard.
    let _ = child.kill();
}

fn stop_backend_tree(app: &tauri::AppHandle, grace: Duration) {
    let state = app.state::<Backend>();
    // take() makes this idempotent: ExitRequested, Exit and prepare_shutdown all
    // land here and only the first one does work.
    let child = state.child.lock().unwrap().take();
    #[cfg(windows)]
    let job = state.job.lock().unwrap().take();

    if let Some(mut child) = child {
        #[cfg(unix)]
        terminate_tree(&mut child, grace);
        #[cfg(windows)]
        terminate_tree(&mut child, job.as_ref(), grace);
        let _ = child.wait(); // reap
    }
    // Windows: dropping the Job closes the last handle, so anything that somehow
    // outlived TerminateJobObject dies here too.
}

/// Stop the backend from the frontend, before an action that will end the
/// process without going through our event loop (see useUpdater.ts). Declared
/// async so Tauri runs it off the main thread — it blocks for up to `grace`.
#[tauri::command]
async fn prepare_shutdown(app: tauri::AppHandle) {
    stop_backend_tree(&app, SHUTDOWN_GRACE);
}

/// None when the backend started normally; otherwise a human-readable reason we
/// refused to start one (see start_backend). Lets the UI say something better
/// than "backend unreachable" when the port is held by a foreign process.
#[tauri::command]
fn backend_status(app: tauri::AppHandle) -> Option<String> {
    app.state::<Backend>().conflict.lock().unwrap().clone()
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
        // App-defined commands need no capability entry (the v2 ACL covers
        // plugin commands only).
        .invoke_handler(tauri::generate_handler![prepare_shutdown, backend_status])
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
            // Covers a normal quit only: the updater's install path exits the
            // process without running the event loop, which is why the frontend
            // calls prepare_shutdown first and why the job object exists.
            if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
                stop_backend_tree(app, SHUTDOWN_GRACE);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The regression test for the orphaned-worker bug: the thing we kill must
    /// be the whole tree, not just the process we spawned. Mirrors what map
    /// analysis does (backend spawns Pool workers) with a shell stand-in.
    #[cfg(unix)]
    #[test]
    fn stop_backend_tree_kills_grandchildren() {
        use std::io::BufRead;

        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("sleep 120 & echo $!; wait")
            .stdout(Stdio::piped());
        configure_backend_process(&mut cmd);
        let mut child = cmd.spawn().expect("spawn /bin/sh");

        let mut line = String::new();
        std::io::BufReader::new(child.stdout.take().expect("stdout"))
            .read_line(&mut line)
            .expect("grandchild pid");
        let grandchild: i32 = line.trim().parse().expect("pid");
        assert_eq!(
            unsafe { libc::kill(grandchild, 0) },
            0,
            "grandchild should be alive before we stop the tree"
        );

        terminate_tree(&mut child, Duration::from_millis(300));
        let _ = child.wait();

        let until = Instant::now() + Duration::from_secs(3);
        loop {
            if unsafe { libc::kill(grandchild, 0) } != 0 {
                break; // ESRCH — gone
            }
            assert!(
                Instant::now() < until,
                "grandchild {grandchild} survived stop_backend_tree"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[cfg(windows)]
    fn pid_alive(pid: u32) -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{
            OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
        };
        unsafe {
            let h = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
            if (h as isize) == 0 {
                return false;
            }
            let state = WaitForSingleObject(h, 0);
            let _ = CloseHandle(h);
            state == WAIT_TIMEOUT
        }
    }

    #[cfg(windows)]
    #[test]
    fn stop_backend_tree_kills_grandchildren() {
        use std::io::BufRead;

        // PowerShell stands in for the Pool: it starts a detached grandchild and
        // prints its PID, then blocks like the backend's request loop.
        let mut cmd = Command::new("powershell");
        cmd.args([
            "-NoProfile",
            "-Command",
            "$p = Start-Process ping -ArgumentList '-n','300','127.0.0.1' -PassThru; \
             Write-Output $p.Id; Start-Sleep -Seconds 300",
        ])
        .stdout(Stdio::piped());
        configure_backend_process(&mut cmd);

        let job = win_job::Job::create().expect("job object");
        let mut child = cmd.spawn().expect("spawn powershell");
        assert!(job.assign(&child), "assign to job");

        let mut line = String::new();
        std::io::BufReader::new(child.stdout.take().expect("stdout"))
            .read_line(&mut line)
            .expect("grandchild pid");
        let grandchild: u32 = line.trim().parse().expect("pid");
        assert!(pid_alive(grandchild), "grandchild should be alive");

        terminate_tree(&mut child, Some(&job), Duration::from_millis(300));
        let _ = child.wait();

        let until = Instant::now() + Duration::from_secs(3);
        while pid_alive(grandchild) {
            assert!(
                Instant::now() < until,
                "grandchild {grandchild} survived stop_backend_tree"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}
