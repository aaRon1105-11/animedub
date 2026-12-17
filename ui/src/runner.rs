use std::io::{BufRead, BufReader};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

use crate::events::{parse_event_line, ParsedEvent};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone)]
pub struct RunnerHandle {
    pub cancel_flag: Arc<AtomicBool>,
    pub job_handle: Arc<Mutex<Option<isize>>>, // store HANDLE as isize
}

pub struct RunConfig {
    pub input_path: PathBuf,
    pub start_s: Option<String>,
    pub length_s: Option<String>,
    pub quality_best: bool,
    pub repo_root: PathBuf,
    pub on_event: Arc<dyn Fn(ParsedEvent) + Send + Sync + 'static>,
    pub on_log_line: Arc<dyn Fn(String) + Send + Sync + 'static>,
    pub on_process_exit: Arc<dyn Fn(i32) + Send + Sync + 'static>,
}

pub fn find_repo_root(start_exe_dir: &Path) -> PathBuf {
    // 1) env ANIMEDUB_ROOT
    if let Ok(v) = std::env::var("ANIMEDUB_ROOT") {
        let p = PathBuf::from(v);
        if p.join("pyproject.toml").exists() && p.join("animedub").is_dir() {
            return p;
        }
    }
    // 2) walk up from exe dir to find pyproject.toml and animedub dir
    let mut cur = Some(start_exe_dir.to_path_buf());
    while let Some(dir) = cur {
        if dir.join("pyproject.toml").exists() && dir.join("animedub").is_dir() {
            return dir;
        }
        cur = dir.parent().map(|p| p.to_path_buf());
    }
    // 3) fallback
    PathBuf::from(r"D:\ClaudeWork\AnimeDub")
}

fn create_kill_on_close_job() -> Option<isize> {
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return None;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &mut info as *mut _ as *mut _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            CloseHandle(job);
            return None;
        }
        Some(job as isize)
    }
}

pub fn spawn_runner(cfg: RunConfig) -> RunnerHandle {
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let job_handle: Arc<Mutex<Option<isize>>> = Arc::new(Mutex::new(None));
    let handle = RunnerHandle {
        cancel_flag: cancel_flag.clone(),
        job_handle: job_handle.clone(),
    };

    thread::spawn(move || {
        let root = cfg.repo_root.clone();
        let py = root.join(".venv").join("Scripts").join("python.exe");
        let mut cmd = Command::new(&py);
        cmd.arg("-m").arg("animedub").arg("run").arg(&cfg.input_path);

        if let Some(s) = &cfg.start_s {
            if !s.trim().is_empty() {
                cmd.arg("--start").arg(s.trim());
            }
        }
        if let Some(d) = &cfg.length_s {
            if !d.trim().is_empty() {
                cmd.arg("--dur").arg(d.trim());
            }
        }
        cmd.arg("--json-progress");

        if cfg.quality_best {
            cmd.arg("--sep-overlap").arg("8");
            cmd.arg("--emo-alpha").arg("0.6");
            cmd.arg("--enable-prosody");
            cmd.arg("--enable-director");
            cmd.arg("--emo-route").arg("auto");
            cmd.arg("--rerank-n").arg("3");
            cmd.arg("--rerank-top-pct").arg("0.30");
        }

        cmd.current_dir(&root)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                (cfg.on_log_line)(format!("Failed to spawn python: {e}"));
                (cfg.on_process_exit)(-1);
                return;
            }
        };

        // Create job and assign child process
        let job = create_kill_on_close_job();
        if let Some(j) = job {
            // AssignProcessToJobObject needs the process HANDLE, not the PID.
            let ok = unsafe { AssignProcessToJobObject(j as _, child.as_raw_handle() as _) };
            if ok == 0 {
                (cfg.on_log_line)("warning: could not attach the job object; cancel may leave child processes".into());
            }
            *job_handle.lock().unwrap() = Some(j);
            if cancel_flag.load(Ordering::SeqCst) {
                unsafe { TerminateJobObject(j as _, 1); }
            }
        }

        let mut readers = Vec::new();
        // read stdout
        if let Some(stdout) = child.stdout.take() {
            let on_event = cfg.on_event.clone();
            let on_log = cfg.on_log_line.clone();
            readers.push(thread::spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    match line {
                        Ok(l) => {
                            if let Some(ev) = parse_event_line(&l) {
                                on_event(ev);
                            } else {
                                on_log(l);
                            }
                        }
                        Err(_) => break,
                    }
                }
            }));
        }
        // read stderr
        if let Some(stderr) = child.stderr.take() {
            let on_log = cfg.on_log_line.clone();
            readers.push(thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines() {
                    if let Ok(l) = line {
                        on_log(l);
                    } else {
                        break;
                    }
                }
            }));
        }

        // wait
        let status = child.wait();
        // Drain both pipes first so the final "done" event reaches the UI before the exit callback.
        for r in readers {
            let _ = r.join();
        }
        // Take the handle out so a late cancel can't touch a closed handle.
        if let Some(j) = job_handle.lock().unwrap().take() {
            unsafe { CloseHandle(j as _); }
        }
        if cancel_flag.load(Ordering::SeqCst) {
            return; // the UI already shows "Cancelled"
        }
        match status {
            Ok(s) => {
                let code = s.code().unwrap_or(-1);
                (cfg.on_process_exit)(code);
            }
            Err(_) => {
                (cfg.on_process_exit)(-1);
            }
        }
    });

    handle
}

pub fn cancel_runner(handle: &RunnerHandle) {
    handle.cancel_flag.store(true, Ordering::SeqCst);
    if let Some(j) = *handle.job_handle.lock().unwrap() {
        unsafe {
            let _ = TerminateJobObject(j as _, 1);
        }
    }
}
