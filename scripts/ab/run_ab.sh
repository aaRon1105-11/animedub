#!/usr/bin/env bash
# Stepwise A/B on the Witch Hat 653-773 s window. One variant at a time
# (the GPU lock serialises the models anyway). Stops at the first failure.
set -uo pipefail
cd /d/ClaudeWork/AnimeDub
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
VIDEO='C:\Users\aaron\Downloads\AnimePahe_Tongari_Boushi_no_Atelier_-_03_360p_FLE.mp4'
REF='C:\Users\aaron\Downloads\AnimePahe_Tongari_Boushi_no_Atelier_Eng_Dub_-_03_360p_FLE.mp4'
CTX="Witch Hat Atelier: Coco, a girl apprenticed to the witch Qifrey, studies with fellow apprentices Agott, Tetia and Richeh. Magic is drawn with special ink."
LOG=work/ab/ab.log

step() { echo "=== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
run() {  # run VARIANT [extra args]
  local v=$1; shift
  "$PY" -m animedub run "$VIDEO" --start 653 --dur 120 --workdir "work/ab/$v" \
    --context "$CTX" --out "work/ab/$v/dubbed.mp4" "$@" </dev/null >>"work/ab/$v/run.log" 2>&1 \
    || { step "FAILED $v ($*), see work/ab/$v/run.log"; exit 1; }
}
compare() {
  "$PY" -m animedub compare "work/ab/$1" "$REF" >>"work/ab/$1/run.log" 2>&1 \
    || { step "FAILED compare $1"; exit 1; }
  step "done $1"
}
make() { "$PY" scripts/ab/make_variant.py "$@" | tee -a "$LOG" || exit 1; }

ONLY=${1:-all}

if [[ $ONLY == all || $ONLY == ab0 ]]; then
  step "ab0 baseline rerun (TTS sampling noise)"
  make ab0
  run ab0; compare ab0
fi

if [[ $ONLY == all || $ONLY == ab1 ]]; then
  step "ab1 emo_alpha 0.6"
  make ab1 emo_alpha=0.6
  run ab1; compare ab1
fi

if [[ $ONLY == all || $ONLY == ab2 ]]; then
  step "ab2 ab1 + sep_overlap 8 (re-separate, rebuild speaker refs, keep segments + text)"
  make ab2 --from-variant ab1 sep_overlap=8
  "$PY" -c "import json;j=json.load(open('work/ab/ab2/job.json',encoding='utf-8'));print({s['id']:s.get('speaker') for s in j['segments']})" > work/ab/ab2/speakers_before.txt
  "$PY" -m animedub stage prepare work/ab/ab2 </dev/null >>work/ab/ab2/run.log 2>&1 || { step "FAILED ab2 prepare"; exit 1; }
  "$PY" -m animedub stage speakers work/ab/ab2 >>work/ab/ab2/run.log 2>&1 || { step "FAILED ab2 speakers"; exit 1; }
  "$PY" -c "import json;j=json.load(open('work/ab/ab2/job.json',encoding='utf-8'));print({s['id']:s.get('speaker') for s in j['segments']})" > work/ab/ab2/speakers_after.txt
  cmp -s work/ab/ab2/speakers_before.txt work/ab/ab2/speakers_after.txt \
    && step "ab2 speaker labels unchanged" || step "ab2 WARNING speaker labels changed"
  run ab2; compare ab2
fi

if [[ $ONLY == all || $ONLY == ab3 ]]; then
  step "ab3 ab2 + prosody + director + emo_route auto"
  make ab3 --from-variant ab2 enable_prosody=true enable_director=true 'emo_route="auto"' min_emo_audio_dur=1.2
  run ab3 --from prosody --to prosody
  P10=$("$PY" -c "import json;j=json.load(open('work/ab/ab3/job.json',encoding='utf-8'));print(j['stats']['prosody']['vocal_snr_db']['p10'])")
  step "ab3 vocal SNR p10 = $P10 dB -> snr_fallback_db"
  run ab3 --snr-fallback-db "$P10"
  compare ab3
fi

if [[ $ONLY == all || $ONLY == ab4 ]]; then
  step "ab4 ab3 + rerank_n 3, top 30%"
  make ab4 --from-variant ab3 rerank_n=3 rerank_top_pct=0.30
  run ab4; compare ab4
fi

if [[ $ONLY == all || $ONLY == ab5 ]]; then
  step "ab5 ab4 settings + vad_merge_gap 0.20 (re-ASR)"
  make ab5 --from-variant ab4 vad_merge_gap=0.20
  run ab5 --from asr
  compare ab5
fi
step "ALL DONE"
