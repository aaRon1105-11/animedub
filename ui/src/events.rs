use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct RunStart {
    pub workdir: Option<String>,
    pub video: Option<String>,
    pub stages: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct StageEvent {
    pub stage: String,
    pub group: String,
    pub state: String,
    pub sec: Option<f64>,
    pub counts: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct LineEvent {
    pub stage: String,
    pub i: i64,
    pub n: i64,
    pub seg: Option<Value>,
    pub speaker: Option<String>,
    pub sec_per_take: Option<f64>,
    pub takes: Option<i64>,
    pub elapsed_s: Option<f64>,
    pub eta_s: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct DoneEvent {
    pub rc: i64,
    pub output: Option<String>,
    pub workdir: Option<String>,
}

#[derive(Debug, Clone)]
pub enum ParsedEvent {
    RunStart(RunStart),
    Stage(StageEvent),
    Line(LineEvent),
    Warn(String),
    Error { stage: Option<String>, msg: String },
    Done(DoneEvent),
    Unknown(Value),
}

#[derive(Debug, Deserialize)]
struct Envelope {
    v: Option<i64>,
    ev: Option<String>,
}

pub fn parse_event_line(line: &str) -> Option<ParsedEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Try JSON parse
    let v: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => return None, // caller should treat as plain text log
    };
    let env: Envelope = match serde_json::from_value(v.clone()) {
        Ok(e) => e,
        Err(_) => return Some(ParsedEvent::Unknown(v)),
    };
    let ev_name = env.ev.unwrap_or_default();
    match ev_name.as_str() {
        "run_start" => {
            let workdir = v.get("workdir").and_then(|x| x.as_str()).map(|s| s.to_string());
            let video = v.get("video").and_then(|x| x.as_str()).map(|s| s.to_string());
            let stages = v
                .get("stages")
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            Some(ParsedEvent::RunStart(RunStart { workdir, video, stages }))
        }
        "stage" => {
            let stage = v.get("stage").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let group = v.get("group").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let state = v.get("state").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let sec = v.get("sec").and_then(|x| x.as_f64());
            let counts = v.get("counts").cloned();
            Some(ParsedEvent::Stage(StageEvent { stage, group, state, sec, counts }))
        }
        "line" => {
            let stage = v.get("stage").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let i = v.get("i").and_then(|x| x.as_i64()).unwrap_or(0);
            let n = v.get("n").and_then(|x| x.as_i64()).unwrap_or(0);
            let seg = v.get("seg").cloned();
            let speaker = v.get("speaker").and_then(|x| x.as_str()).map(|s| s.to_string());
            let sec_per_take = v.get("sec_per_take").and_then(|x| x.as_f64());
            let takes = v.get("takes").and_then(|x| x.as_i64());
            let elapsed_s = v.get("elapsed_s").and_then(|x| x.as_f64());
            let eta_s = v.get("eta_s").and_then(|x| x.as_f64());
            Some(ParsedEvent::Line(LineEvent { stage, i, n, seg, speaker, sec_per_take, takes, elapsed_s, eta_s }))
        }
        "warn" => {
            let msg = v.get("msg").and_then(|x| x.as_str()).unwrap_or("").to_string();
            Some(ParsedEvent::Warn(msg))
        }
        "error" => {
            let stage = v.get("stage").and_then(|x| x.as_str()).map(|s| s.to_string());
            let msg = v.get("msg").and_then(|x| x.as_str()).unwrap_or("").to_string();
            Some(ParsedEvent::Error { stage, msg })
        }
        "done" => {
            let rc = v.get("rc").and_then(|x| x.as_i64()).unwrap_or(-1);
            let output = v.get("output").and_then(|x| x.as_str()).map(|s| s.to_string());
            let workdir = v.get("workdir").and_then(|x| x.as_str()).map(|s| s.to_string());
            Some(ParsedEvent::Done(DoneEvent { rc, output, workdir }))
        }
        _ => Some(ParsedEvent::Unknown(v)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_run_start() {
        let s = r#"{"v":1,"ev":"run_start","workdir":"D:\\x","video":"a.mp4","stages":["extract","separate"]}"#;
        match parse_event_line(s) {
            Some(ParsedEvent::RunStart(rs)) => {
                assert_eq!(rs.workdir.unwrap(), "D:\\x");
                assert_eq!(rs.stages.len(), 2);
            }
            other => panic!("unexpected: {:?}", other),
        }
    }

    #[test]
    fn parse_stage() {
        let s = r#"{"v":1,"ev":"stage","stage":"separate","group":"separate","state":"start","sec":null,"counts":null}"#;
        match parse_event_line(s) {
            Some(ParsedEvent::Stage(st)) => {
                assert_eq!(st.stage, "separate");
                assert_eq!(st.group, "separate");
                assert_eq!(st.state, "start");
            }
            other => panic!("unexpected: {:?}", other),
        }
    }

    #[test]
    fn parse_line() {
        let s = r#"{"v":1,"ev":"line","stage":"dub","i":3,"n":14,"seg":null,"speaker":"S0","sec_per_take":5.2,"takes":3,"elapsed_s":10.0,"eta_s":55.0}"#;
        match parse_event_line(s) {
            Some(ParsedEvent::Line(le)) => {
                assert_eq!(le.i, 3);
                assert_eq!(le.n, 14);
                assert_eq!(le.speaker.unwrap(), "S0");
            }
            other => panic!("unexpected: {:?}", other),
        }
    }

    #[test]
    fn parse_done() {
        let s = r#"{"v":1,"ev":"done","rc":0,"output":"out.mp4","workdir":"w"}"#;
        match parse_event_line(s) {
            Some(ParsedEvent::Done(d)) => {
                assert_eq!(d.rc, 0);
                assert_eq!(d.output.unwrap(), "out.mp4");
            }
            other => panic!("unexpected: {:?}", other),
        }
    }

    #[test]
    fn parse_warn_error() {
        let w = r#"{"v":1,"ev":"warn","msg":"hello"}"#;
        assert!(matches!(parse_event_line(w), Some(ParsedEvent::Warn(m)) if m == "hello"));
        let e = r#"{"v":1,"ev":"error","stage":"mix","msg":"bad"}"#;
        match parse_event_line(e) {
            Some(ParsedEvent::Error { stage, msg }) => {
                assert_eq!(stage.unwrap(), "mix");
                assert_eq!(msg, "bad");
            }
            other => panic!("unexpected: {:?}", other),
        }
    }

    #[test]
    fn parse_plain_is_none() {
        assert!(parse_event_line("not json").is_none());
        assert!(parse_event_line("").is_none());
    }
}
