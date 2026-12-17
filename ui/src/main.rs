#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod events;
mod runner;

use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::os::windows::process::CommandExt;

use slint::{ComponentHandle, ModelRc, VecModel};

slint::include_modules!();

use crate::events::ParsedEvent;
use crate::runner::{cancel_runner, find_repo_root, spawn_runner, RunConfig, RunnerHandle};

const ACCEPTED_EXTS: &[&str] = &[
    "mkv", "mp4", "avi", "mov", "webm", "m4v", "ts", "wav", "mp3", "flac", "m4a", "aac", "ogg", "opus",
];

fn is_accepted_path(p: &str) -> bool {
    let lower = p.to_lowercase();
    for ext in ACCEPTED_EXTS {
        if lower.ends_with(&format!(".{}", ext)) {
            return true;
        }
    }
    false
}

fn format_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;
    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

fn set_stages_from_groups(ui: &MainWindow, group_states: &[(String, StageState)]) {
    // Build in order: separate,speakers,translate,voice,best_take,mix
    let order = ["separate", "speakers", "translate", "voice", "best_take", "mix"];
    let labels = ["SEPARATE", "SPEAKERS", "TRANSLATE", "VOICE", "BEST TAKE", "MIX"];
    let mut vec: Vec<StageView> = Vec::new();
    for (i, key) in order.iter().enumerate() {
        let st = group_states.iter().find(|(g, _)| g == key).map(|(_, s)| *s).unwrap_or(StageState::Idle);
        vec.push(StageView {
            key: (*key).into(),
            label: labels[i].into(),
            state: st,
        });
    }
    let model = std::rc::Rc::new(VecModel::from(vec));
    ui.set_stages(ModelRc::from(model));
}

fn main() {
    // Select software renderer + winit backend explicitly
    let _ = slint::BackendSelector::new()
        .backend_name("winit".into())
        .renderer_name("software".into())
        .select();

    let ui = MainWindow::new().expect("Failed to create main window");

    // Shared state
    let runner_handle: Rc<RefCell<Option<RunnerHandle>>> = Rc::new(RefCell::new(None));
    let log_lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let run_start_time: Rc<RefCell<Option<Instant>>> = Rc::new(RefCell::new(None));
    let group_states: Arc<Mutex<Vec<(String, StageState)>>> = Arc::new(Mutex::new(vec![
        ("separate".to_string(), StageState::Idle),
        ("speakers".to_string(), StageState::Idle),
        ("translate".to_string(), StageState::Idle),
        ("voice".to_string(), StageState::Idle),
        ("best_take".to_string(), StageState::Idle),
        ("mix".to_string(), StageState::Idle),
    ]));

    // Timer for elapsed
    let ui_weak_timer = ui.as_weak();
    let run_start_time_timer = run_start_time.clone();
    let timer = slint::Timer::default();
    timer.start(slint::TimerMode::Repeated, Duration::from_millis(500), move || {
        if let Some(ui) = ui_weak_timer.upgrade() {
            if ui.get_phase() == AppPhase::Running {
                if let Some(st) = *run_start_time_timer.borrow() {
                    let secs = st.elapsed().as_secs();
                    let m = secs / 60;
                    let s = secs % 60;
                    ui.set_elapsed_text(format!("{m}:{s:02}").into());
                }
            }
        }
    });

    // Drag/drop handling via winit accessor
    let ui_weak_drag = ui.as_weak();
    {
        use slint::winit_030::WinitWindowAccessor;
        let _ = ui.window().on_winit_window_event(move |_window, event| {
            use slint::winit_030::winit::event::WindowEvent;
            match event {
                WindowEvent::HoveredFile(path) => {
                    let pstr = path.to_string_lossy().to_string();
                    if is_accepted_path(&pstr) {
                        if let Some(ui) = ui_weak_drag.upgrade() {
                            ui.set_drag_hover(true);
                        }
                    }
                    slint::winit_030::EventResult::Propagate
                }
                WindowEvent::HoveredFileCancelled => {
                    if let Some(ui) = ui_weak_drag.upgrade() {
                        ui.set_drag_hover(false);
                    }
                    slint::winit_030::EventResult::Propagate
                }
                WindowEvent::DroppedFile(path) => {
                    let pstr = path.to_string_lossy().to_string();
                    if let Some(ui) = ui_weak_drag.upgrade() {
                        ui.set_drag_hover(false);
                        if is_accepted_path(&pstr) {
                            let pbuf = PathBuf::from(&pstr);
                            let size_label = if let Ok(meta) = fs::metadata(&pbuf) {
                                format_size(meta.len())
                            } else {
                                "unknown size".into()
                            };
                            ui.set_file_path(pstr.clone().into());
                            ui.set_file_label(pstr.into());
                            ui.set_file_size_label(size_label.into());
                            ui.set_phase(AppPhase::Ready);
                        }
                    }
                    slint::winit_030::EventResult::Propagate
                }
                _ => slint::winit_030::EventResult::Propagate,
            }
        });
    }

    // browse-clicked
    let ui_weak_browse = ui.as_weak();
    ui.on_browse_clicked(move || {
        let ui = match ui_weak_browse.upgrade() {
            Some(u) => u,
            None => return,
        };
        let file = rfd::FileDialog::new()
            .add_filter("Media", &["mkv","mp4","avi","mov","webm","m4v","ts","wav","mp3","flac","m4a","aac","ogg","opus"])
            .pick_file();
        if let Some(p) = file {
            let pstr = p.to_string_lossy().to_string();
            let size_label = if let Ok(meta) = fs::metadata(&p) {
                format_size(meta.len())
            } else {
                "unknown size".into()
            };
            ui.set_file_path(pstr.clone().into());
            ui.set_file_label(pstr.into());
            ui.set_file_size_label(size_label.into());
            ui.set_phase(AppPhase::Ready);
        }
    });

    // clear-file
    let ui_weak_clear = ui.as_weak();
    ui.on_clear_file(move || {
        if let Some(ui) = ui_weak_clear.upgrade() {
            ui.set_file_path("".into());
            ui.set_file_label("DROP VIDEO OR AUDIO HERE".into());
            ui.set_file_size_label("".into());
            ui.set_phase(AppPhase::Idle);
        }
    });

    // start-dub
    let ui_weak_start = ui.as_weak();
    let runner_handle_start = runner_handle.clone();
    let log_lines_start = log_lines.clone();
    let run_start_time_start = run_start_time.clone();
    let group_states_start = group_states.clone();
    ui.on_start_dub(move || {
        let ui = match ui_weak_start.upgrade() {
            Some(u) => u,
            None => return,
        };
        let file_path = ui.get_file_path().to_string();
        if file_path.is_empty() {
            return;
        }
        // reset
        log_lines_start.lock().unwrap().clear();
        ui.set_log_text("".into());
        ui.set_progress_text("".into());
        ui.set_elapsed_text("0:00".into());
        ui.set_output_path("".into());
        ui.set_error_message("".into());
        // reset groups
        let reset_groups: Vec<(String, StageState)> = vec![
            ("separate".into(), StageState::Idle),
            ("speakers".into(), StageState::Idle),
            ("translate".into(), StageState::Idle),
            ("voice".into(), StageState::Idle),
            ("best_take".into(), StageState::Idle),
            ("mix".into(), StageState::Idle),
        ];
        *group_states_start.lock().unwrap() = reset_groups.clone();
        set_stages_from_groups(&ui, &reset_groups);
        ui.set_phase(AppPhase::Running);
        *run_start_time_start.borrow_mut() = Some(Instant::now());

        let start_s = {
            let s = ui.get_start_text().to_string();
            if s.trim().is_empty() { None } else { Some(s) }
        };
        let length_s = {
            let s = ui.get_length_text().to_string();
            if s.trim().is_empty() { None } else { Some(s) }
        };
        let quality_best = ui.get_quality().to_string() == "BEST";

        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let repo_root = find_repo_root(&exe_dir);

        let ui_weak_ev = ui.as_weak();
        let log_lines_ev = log_lines_start.clone();
        let group_states_ev = group_states_start.clone();
        let ui_weak_done = ui.as_weak();

        let log_lines_for_event = log_lines_ev.clone();
        let log_lines_for_log = log_lines_ev.clone();
        let ui_weak_for_log = ui_weak_ev.clone();

        let handle = spawn_runner(RunConfig {
            input_path: PathBuf::from(&file_path),
            start_s,
            length_s,
            quality_best,
            repo_root,
            on_event: Arc::new(move |ev| {
                let ui_weak = ui_weak_ev.clone();
                let log_lines_ev2 = log_lines_for_event.clone();
                let group_states_ev2 = group_states_ev.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_weak.upgrade() {
                        match ev {
                            ParsedEvent::RunStart(rs) => {
                                let _ = rs;
                            }
                            ParsedEvent::Stage(stg) => {
                                let mut gs = group_states_ev2.lock().unwrap();
                                let new_state = match stg.state.as_str() {
                                    "start" => StageState::Active,
                                    "done" => StageState::Done,
                                    "skip" => StageState::Skipped,
                                    "error" => StageState::Error,
                                    _ => StageState::Idle,
                                };
                                for g in gs.iter_mut() {
                                    if g.0 == stg.group {
                                        g.1 = new_state;
                                    }
                                }
                                let gs_clone = gs.clone();
                                drop(gs);
                                set_stages_from_groups(&ui, &gs_clone);
                            }
                            ParsedEvent::Line(le) => {
                                let mut txt = format!("LINE {}/{}", le.i, le.n);
                                if let Some(spk) = &le.speaker {
                                    txt.push_str(&format!("  {spk}"));
                                }
                                if let Some(spt) = le.sec_per_take {
                                    txt.push_str(&format!("  {:.1} s/take", spt));
                                }
                                if let Some(eta) = le.eta_s {
                                    let em = (eta as i64) / 60;
                                    let es = (eta as i64) % 60;
                                    txt.push_str(&format!("  ETA {em}:{es:02}"));
                                }
                                ui.set_progress_text(txt.into());
                            }
                            ParsedEvent::Warn(msg) => {
                                push_log_line_ui(&ui, &log_lines_ev2, &format!("[WARN] {msg}"));
                            }
                            ParsedEvent::Error { stage, msg } => {
                                let s = stage.unwrap_or_else(|| "unknown".into());
                                push_log_line_ui(&ui, &log_lines_ev2, &format!("[ERROR:{s}] {msg}"));
                            }
                            ParsedEvent::Done(d) => {
                                if let Some(out) = d.output {
                                    ui.set_output_path(out.into());
                                }
                            }
                            ParsedEvent::Unknown(_) => {}
                        }
                    }
                });
            }),
            on_log_line: Arc::new(move |line| {
                let ui_weak = ui_weak_for_log.clone();
                let log_lines_ev2 = log_lines_for_log.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_weak.upgrade() {
                        push_log_line_ui(&ui, &log_lines_ev2, &line);
                    }
                });
            }),
            on_process_exit: Arc::new(move |code| {
                let ui_weak = ui_weak_done.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_weak.upgrade() {
                        if code == 0 {
                            ui.set_phase(AppPhase::Done);
                        } else {
                            ui.set_error_message(format!("Process exited with code {code}").into());
                            ui.set_phase(AppPhase::Error);
                        }
                    }
                });
            }),
        });

        *runner_handle_start.borrow_mut() = Some(handle);
    });

    // cancel-run
    let ui_weak_cancel = ui.as_weak();
    let runner_handle_cancel = runner_handle.clone();
    ui.on_cancel_run(move || {
        if let Some(h) = runner_handle_cancel.borrow().as_ref() {
            cancel_runner(h);
        }
        if let Some(ui) = ui_weak_cancel.upgrade() {
            ui.set_error_message("Cancelled by user".into());
            ui.set_phase(AppPhase::Error);
        }
    });

    // toggle-log
    let ui_weak_toggle = ui.as_weak();
    ui.on_toggle_log(move || {
        if let Some(ui) = ui_weak_toggle.upgrade() {
            let cur = ui.get_log_open();
            ui.set_log_open(!cur);
        }
    });

    // play-output
    let ui_weak_play = ui.as_weak();
    ui.on_play_output(move || {
        if let Some(ui) = ui_weak_play.upgrade() {
            let out = ui.get_output_path().to_string();
            if out.is_empty() {
                return;
            }
            // try mpv first
            let mpv_ok = Command::new("mpv").arg(&out).spawn().is_ok();
            if !mpv_ok {
                // fallback: open with default app
                let _ = Command::new("cmd")
                    .args(["/C", "start", "", &out])
                    .creation_flags(0x0800_0000)
                    .spawn();
            }
        }
    });

    // open-folder
    let ui_weak_folder = ui.as_weak();
    ui.on_open_folder(move || {
        if let Some(ui) = ui_weak_folder.upgrade() {
            let out = ui.get_output_path().to_string();
            if out.is_empty() {
                return;
            }
            let _ = Command::new("explorer")
                .raw_arg(format!("/select,\"{}\"", out))
                .spawn();
        }
    });

    // dub-another
    let ui_weak_again = ui.as_weak();
    ui.on_dub_another(move || {
        if let Some(ui) = ui_weak_again.upgrade() {
            ui.set_file_path("".into());
            ui.set_file_label("DROP VIDEO OR AUDIO HERE".into());
            ui.set_file_size_label("".into());
            ui.set_start_text("".into());
            ui.set_length_text("".into());
            ui.set_quality("FAST".into());
            ui.set_progress_text("".into());
            ui.set_elapsed_text("0:00".into());
            ui.set_output_path("".into());
            ui.set_error_message("".into());
            ui.set_log_text("".into());
            ui.set_log_open(false);
            ui.set_phase(AppPhase::Idle);
        }
    });

    ui.run().expect("Failed to run app");
}

fn push_log_line_ui(ui: &MainWindow, log_lines: &Arc<Mutex<Vec<String>>>, line: &str) {
    let mut logs = log_lines.lock().unwrap();
    logs.push(line.to_string());
    if logs.len() > 500 {
        let drain_count = logs.len() - 500;
        logs.drain(0..drain_count);
    }
    let joined = logs.join("\n");
    ui.set_log_text(joined.into());
}
