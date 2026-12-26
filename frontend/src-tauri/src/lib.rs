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

/// The same when the user quits: the backend may still have to write the last change of the
/// open workspaces, slowly on an old disk. It usually leaves at once, and so do we.
const QUIT_GRACE: Duration = Duration::from_millis(6000);

fn backend_addr() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], BACKEND_PORT))
}

// ─────────────────────────────────────────────────────────────────────────────
// Windows: job object
// ─────────────────────────────────────────────────────────────────────────────
// Killing the backend PID is not enough when it has started processes of its own
// (up to v2.1.6 every map analysis did, today only a library might): on Windows each
// is a separate nitida-backend.exe GRANDCHILD that a TerminateProcess on the parent
// leaves running. Those survivors keep resources\nitida-backend\_internal\*.dll
// memory-mapped, and Windows refuses to overwrite a mapped image — which is why the
// NSIS updater silently failed for the v2.1.4 tester.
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
    /// Why there is no backend of ours, for the user. Read by the `backend_status` command.
    problem: Mutex<Option<String>>,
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
    // leader so one killpg() takes its own children with it. Side effect: a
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
    /// A bundled Nitida backend. single_instance guarantees that this user has no second
    /// Nitida window: it is an orphan from a previous session, or belongs to another account.
    Orphan,
    /// Something else — another app, or a developer's `./run.sh` backend. Not
    /// ours to kill, and not ours to talk to either.
    Foreign(&'static str),
}

/// One-shot HTTP/1.1 exchange on loopback, without a body. Deliberately hand-rolled: the only
/// requests Rust ever makes are GET /api/health and POST /api/shutdown against our own
/// server, which isn't worth an HTTP client crate (and the updater's reqwest is not a
/// dependency we control).
fn loopback(method: &str, path: &str, timeout: Duration) -> Option<String> {
    let mut stream = TcpStream::connect_timeout(&backend_addr(), timeout).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {BACKEND_HOST}:{BACKEND_PORT}\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n"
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
    let body = match loopback("GET", "/api/health", Duration::from_millis(1500)) {
        Some(b) => b.chars().filter(|c| !c.is_whitespace()).collect::<String>(),
        None => return PortOwner::Foreign("another program"),
    };
    // /api/health answers {"status":"ok","app":"Nitida","version":…,"bundled":…}.
    // `bundled` is what separates one of our shipped backends from a developer's
    // `./run.sh` server — we must never kill the latter.
    if body.contains("\"app\":\"Nitida\"") {
        if body.contains("\"bundled\":true") {
            PortOwner::Orphan
        } else {
            PortOwner::Foreign("a development version of Nitida")
        }
    } else {
        PortOwner::Foreign("another program")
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
/// as one of our own bundled backends. Kill by image name on purpose: processes that the
/// orphan has started do not hold the port but must go too. The system does not let us stop
/// one that belongs to another account: the port then stays taken.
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
///
/// The error is for the user, who sees it instead of the app (EngineGate.tsx).
fn start_backend(app: &tauri::AppHandle) -> Result<(), String> {
    // Before anything else: is :8000 already taken? If it is and we spawn
    // anyway, our backend dies with "address already in use" and the UI happily
    // talks to whatever is there instead.
    match probe_port() {
        PortOwner::Free => {}
        PortOwner::Orphan => {
            eprintln!("[nitida] a stale nitida-backend still owns :8000 — reclaiming it");
            if !reclaim_stale_backend() {
                return Err(
                    "Nitida is already running on this computer, probably in the account of \
                     another user. Close it there, then try again."
                        .into(),
                );
            }
        }
        // Never kill it, never silently use it.
        PortOwner::Foreign(what) => {
            return Err(format!(
                "Nitida needs the port {BACKEND_PORT} of this computer, and {what} is using it. \
                 Close that program, then try again."
            ));
        }
    }

    let resource_dir = app.path().resource_dir().map_err(|e| {
        format!("Nitida cannot find its own files ({e}). Install it again.")
    })?;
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
    // where it could start a process of its own.
    #[cfg(windows)]
    let job = win_job::Job::create();

    let child = cmd.spawn().map_err(|e| {
        format!(
            "Nitida could not start its engine ({e}). An antivirus program may have blocked or \
             removed it: allow {}, or install Nitida again.",
            backend_exe.display()
        )
    })?;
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
                     orphaned children are possible"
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
    Ok(())
}

/// Wait for the backend to end by itself, at most for `grace`.
fn wait_for_exit(child: &mut Child, grace: Duration) {
    let until = Instant::now() + grace;
    while Instant::now() < until {
        if matches!(child.try_wait(), Ok(Some(_))) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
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
    wait_for_exit(child, grace);
    // Unconditional: the backend may well have exited cleanly while leaving its
    // own children behind — they are in the same group, so this is what reaps
    // them. ESRCH when the group is already empty is exactly what we want.
    // (try_wait() above reaps the child, so in theory the PID could be recycled
    // before this line; hitting the wrong process would additionally require the
    // recycled PID to be a process-group leader within those microseconds.)
    unsafe {
        libc::kill(-pid, libc::SIGKILL);
    }
}

/// Windows: there is no signal to ask a process politely, so ask over HTTP — the backend then
/// saves the open workspaces and leaves. TerminateJobObject ends every descendant that is
/// left, or all of them when nobody answered.
#[cfg(windows)]
fn terminate_tree(child: &mut Child, job: Option<&win_job::Job>, grace: Duration) {
    if matches!(child.try_wait(), Ok(None))
        && loopback("POST", "/api/shutdown", Duration::from_millis(500)).is_some()
    {
        wait_for_exit(child, grace);
    }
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

/// None when the backend was started; otherwise why not (see start_backend). Not async: it
/// runs on the main thread, so the answer comes after `setup` has finished.
#[tauri::command]
fn backend_status(app: tauri::AppHandle) -> Option<String> {
    app.state::<Backend>().problem.lock().unwrap().clone()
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
            if let Err(problem) = start_backend(app.handle()) {
                eprintln!("[nitida] {problem}");
                *app.state::<Backend>().problem.lock().unwrap() = Some(problem);
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the Nitida application")
        .run(|app, event| {
            // Covers a normal quit only: the updater's install path exits the
            // process without running the event loop, which is why the frontend
            // calls prepare_shutdown first and why the job object exists.
            if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
                stop_backend_tree(app, QUIT_GRACE);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The regression test for the orphaned-worker bug of v2.1.4: the thing we kill must
    /// be the whole tree, not just the process we spawned. A shell stands in for a backend
    /// that has started a process.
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

        // PowerShell stands in for the backend: it starts a detached grandchild and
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
