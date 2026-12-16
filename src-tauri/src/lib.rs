use serde::Serialize;
use std::fs::{create_dir_all, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Manager, RunEvent};

#[cfg(windows)]
mod win_process {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    const CREATE_NO_WINDOW: u32 = 0x08000000;

    pub struct JobHandle(HANDLE);
    unsafe impl Send for JobHandle {}
    unsafe impl Sync for JobHandle {}

    impl Drop for JobHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    pub fn configure_command(cmd: &mut Command) {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    pub fn assign_child_to_kill_job(child: &Child) -> Result<JobHandle, String> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return Err("CreateJobObjectW returned null".to_string());
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let set_ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &mut info as *mut _ as *mut core::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if set_ok == 0 {
                CloseHandle(job);
                return Err("SetInformationJobObject failed".to_string());
            }
            let proc_handle = child.as_raw_handle() as HANDLE;
            if AssignProcessToJobObject(job, proc_handle) == 0 {
                CloseHandle(job);
                return Err("AssignProcessToJobObject failed".to_string());
            }
            Ok(JobHandle(job))
        }
    }
}

#[derive(Clone, Serialize)]
pub struct BackendStatusPayload {
    pub ready: bool,
    pub url: Option<String>,
    pub error: Option<String>,
    pub version: String,
    pub logs_dir: Option<String>,
}

struct BackendInner {
    ready: bool,
    url: Option<String>,
    error: Option<String>,
    version: String,
    logs_dir: PathBuf,
    child: Option<Child>,
    #[cfg(windows)]
    _job: Option<win_process::JobHandle>,
}

struct BackendManager {
    inner: Arc<Mutex<BackendInner>>,
}

impl BackendManager {
    fn shutdown(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(mut child) = guard.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            #[cfg(windows)]
            {
                guard._job = None;
            }
        }
    }
}

fn resolve_data_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("FOXET_DATA_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("foxet");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("foxet");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("foxet");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("foxet");
    }
    std::env::temp_dir().join("foxet")
}

fn append_desktop_log(logs_dir: &Path, level: &str, message: &str) {
    if create_dir_all(logs_dir).is_err() {
        return;
    }
    let log_path = logs_dir.join("desktop.log");
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(file, "[{ts}] [{level}] foxet.desktop: {message}");
    }
}

fn allocate_free_local_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|err| format!("Failed to bind free local TCP port: {err}"))?;
    let addr = listener
        .local_addr()
        .map_err(|err| format!("Failed to inspect allocated local port: {err}"))?;
    Ok(addr.port())
}

fn find_bundled_backend(app: &AppHandle) -> Option<(PathBuf, Option<PathBuf>)> {
    let exe_name = if cfg!(windows) {
        "foxet-backend.exe"
    } else {
        "foxet-backend"
    };

    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Ok(res_dir) = app.path().resource_dir() {
        search_roots.push(res_dir.clone());
    }
    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(parent) = current_exe.parent() {
            search_roots.push(parent.to_path_buf());
            search_roots.push(parent.join("resources"));
        }
    }

    for root in search_roots {
        let bin_dir = root.join("bin");
        let resolved_bin = if bin_dir.is_dir() {
            Some(bin_dir)
        } else {
            None
        };

        let backend_candidates = [
            root.join("backend").join(exe_name),
            root.join("backend").join("foxet-backend").join(exe_name),
        ];
        for candidate in backend_candidates {
            if candidate.is_file() {
                return Some((candidate, resolved_bin));
            }
        }
    }
    None
}

fn find_dev_backend() -> Option<(PathBuf, PathBuf)> {
    let cwd = std::env::current_dir().ok()?;
    let candidates = [cwd.clone(), cwd.join("..")];
    for base in candidates {
        let backend_dir = base.join("backend");
        if !backend_dir.join("app").join("main.py").is_file() {
            continue;
        }
        #[cfg(windows)]
        let venv_python = backend_dir.join(".venv").join("Scripts").join("python.exe");
        #[cfg(not(windows))]
        let venv_python = backend_dir.join(".venv").join("bin").join("python");

        if venv_python.is_file() {
            return Some((venv_python, backend_dir));
        }
        return Some((PathBuf::from("python"), backend_dir));
    }
    None
}

fn probe_backend_health(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect_timeout(
        &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
        Duration::from_millis(600),
    ) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(800)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut body = String::new();
    if stream.read_to_string(&mut body).is_err() {
        return false;
    }
    (body.starts_with("HTTP/1.1 200") || body.starts_with("HTTP/1.0 200"))
        && (body.contains("\"status\":\"ok\"") || body.contains("\"status\": \"ok\""))
}

fn start_backend(app: &AppHandle, shared: Arc<Mutex<BackendInner>>) {
    let logs_dir = shared
        .lock()
        .map(|g| g.logs_dir.clone())
        .unwrap_or_else(|_| resolve_data_dir().join("logs"));

    let port = match allocate_free_local_port() {
        Ok(p) => p,
        Err(err) => {
            append_desktop_log(&logs_dir, "ERROR", &err);
            if let Ok(mut guard) = shared.lock() {
                guard.error = Some(err);
            }
            return;
        }
    };

    let mut cmd: Command;
    if let Some((backend_exe, bin_dir)) = find_bundled_backend(app) {
        append_desktop_log(
            &logs_dir,
            "INFO",
            &format!(
                "Launching bundled backend {} on 127.0.0.1:{}",
                backend_exe.display(),
                port
            ),
        );
        cmd = Command::new(&backend_exe);
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()]);
        if let Some(parent) = backend_exe.parent() {
            cmd.current_dir(parent);
        }
        if let Some(ref bin_path) = bin_dir {
            cmd.env("FOXET_BIN_DIR", bin_path);
        }
    } else if let Some((python_exe, backend_dir)) = find_dev_backend() {
        append_desktop_log(
            &logs_dir,
            "INFO",
            &format!(
                "Launching dev Python backend ({}) on 127.0.0.1:{}",
                python_exe.display(),
                port
            ),
        );
        cmd = Command::new(&python_exe);
        cmd.args(["-m", "app.main", "--host", "127.0.0.1", "--port", &port.to_string()]);
        cmd.current_dir(&backend_dir);
    } else {
        let msg = "Bundled Foxet backend executable was not found in app resources.".to_string();
        append_desktop_log(&logs_dir, "ERROR", &msg);
        if let Ok(mut guard) = shared.lock() {
            guard.error = Some(msg);
        }
        return;
    }

    cmd.env("FOXET_HOST", "127.0.0.1");
    cmd.env("FOXET_PORT", port.to_string());
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::null());
    #[cfg(windows)]
    win_process::configure_command(&mut cmd);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("Failed to spawn local Foxet backend: {err}");
            append_desktop_log(&logs_dir, "ERROR", &msg);
            if let Ok(mut guard) = shared.lock() {
                guard.error = Some(msg);
            }
            return;
        }
    };

    #[cfg(windows)]
    let job_handle = match win_process::assign_child_to_kill_job(&child) {
        Ok(handle) => Some(handle),
        Err(err) => {
            append_desktop_log(
                &logs_dir,
                "WARN",
                &format!("Could not bind backend to Windows Job Object: {err}"),
            );
            None
        }
    };

    if let Ok(mut guard) = shared.lock() {
        guard.child = Some(child);
        #[cfg(windows)]
        {
            guard._job = job_handle;
        }
    }

    let health_shared = Arc::clone(&shared);
    std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(45);
        while Instant::now() < deadline {
            if let Ok(mut guard) = health_shared.lock() {
                if let Some(ref mut proc_child) = guard.child {
                    if let Ok(Some(exit_status)) = proc_child.try_wait() {
                        let msg = format!(
                            "Foxet backend exited prematurely with status {exit_status}. Check backend.log for details."
                        );
                        append_desktop_log(&logs_dir, "ERROR", &msg);
                        guard.error = Some(msg);
                        return;
                    }
                }
            }

            if probe_backend_health(port) {
                let url = format!("http://127.0.0.1:{port}");
                append_desktop_log(&logs_dir, "INFO", &format!("Backend healthy at {url}"));
                if let Ok(mut guard) = health_shared.lock() {
                    guard.ready = true;
                    guard.url = Some(url);
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }

        let timeout_msg = "Timed out waiting for local Foxet backend /api/health.".to_string();
        append_desktop_log(&logs_dir, "ERROR", &timeout_msg);
        if let Ok(mut guard) = health_shared.lock() {
            guard.error = Some(timeout_msg);
        }
    });
}

#[tauri::command]
fn get_backend_status(state: tauri::State<'_, BackendManager>) -> BackendStatusPayload {
    match state.inner.lock() {
        Ok(guard) => BackendStatusPayload {
            ready: guard.ready,
            url: guard.url.clone(),
            error: guard.error.clone(),
            version: guard.version.clone(),
            logs_dir: Some(guard.logs_dir.to_string_lossy().to_string()),
        },
        Err(_) => BackendStatusPayload {
            ready: false,
            url: None,
            error: Some("Internal desktop state lock error.".to_string()),
            version: env!("CARGO_PKG_VERSION").to_string(),
            logs_dir: None,
        },
    }
}

#[tauri::command]
fn open_logs_folder(state: tauri::State<'_, BackendManager>) -> Result<String, String> {
    let logs_dir = state
        .inner
        .lock()
        .map(|g| g.logs_dir.clone())
        .map_err(|_| "Internal desktop state lock error.".to_string())?;
    create_dir_all(&logs_dir).map_err(|e| format!("Failed to create logs folder: {e}"))?;

    #[cfg(windows)]
    {
        Command::new("explorer")
            .arg(&logs_dir)
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&logs_dir)
            .spawn()
            .map_err(|e| format!("Failed to open Finder: {e}"))?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(&logs_dir)
            .spawn()
            .map_err(|e| format!("Failed to open file manager: {e}"))?;
    }

    Ok(logs_dir.to_string_lossy().to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let logs_dir = resolve_data_dir().join("logs");
    let app_version = env!("CARGO_PKG_VERSION").to_string();
    append_desktop_log(
        &logs_dir,
        "INFO",
        &format!("Starting Foxet Desktop v{app_version}"),
    );

    let shared = Arc::new(Mutex::new(BackendInner {
        ready: false,
        url: None,
        error: None,
        version: app_version,
        logs_dir: logs_dir.clone(),
        child: None,
        #[cfg(windows)]
        _job: None,
    }));

    let builder = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.show();
                let _ = win.set_focus();
            }
        }))
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .manage(BackendManager {
            inner: Arc::clone(&shared),
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_status,
            open_logs_folder
        ])
        .setup({
            let setup_shared = Arc::clone(&shared);
            move |app| {
                start_backend(app.handle(), setup_shared);
                Ok(())
            }
        });

    let app = builder
        .build(tauri::generate_context!())
        .expect("error while building Foxet Tauri desktop app");

    app.run(move |app_handle, event| {
        if let RunEvent::Exit = event {
            append_desktop_log(&logs_dir, "INFO", "Foxet Desktop exiting; terminating backend");
            let state = app_handle.state::<BackendManager>();
            state.shutdown();
        }
    });
}
