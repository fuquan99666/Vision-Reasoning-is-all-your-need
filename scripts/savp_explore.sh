#!/usr/bin/env bash
# Reproduce one phase at a time. Keep each output folder paired with its manifest.
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" HF_HUB_OFFLINE=1
out=results/savp_replay/dev45/explore
py=.venv/bin/python
run_saver_experiment() {
    local name=$1 split=$2 conditions=$3
    local extra=()
    if [[ "$name" == *_smoke || "$name" == missing ]]; then extra+=(savp.replay_verify=true); fi
    if [[ -f "$out/$name/records.jsonl" ]]; then
        "$py" -m scripts.savp_audit_search "$name"
        return
    fi
    "$py" -m vreason run savp_cot --model Qwen3-VL-8B-Thinking --config configs/savp/phase15_dev45.json \
        --gpu 0 --output "$out/$name" --set "savp.conditions=$conditions" savp.replay_recompute=true \
        "diag.data_path=$out/$split.jsonl" "${extra[@]}" >"$out/$name.log" 2>&1
    "$py" -m scripts.savp_audit_search "$name"
}
case "${1:-all}" in
    prepare)
        "$py" -m scripts.savp_splits
        "$py" -m scripts.savp_offline_search >"$out/roles.log"
        ;;
    control)
        arms='["replay_rebuild","replay_c256","replay_c512"]'
        run_saver_experiment control_smoke ../preflight/smoke4_questions "$arms"
        run_saver_experiment control same "$arms"
        ;;
    missing) run_saver_experiment missing missing '["replay_rebuild_all"]' ;;
    smoke) run_saver_experiment dynamic_smoke smoke '["replay_s2","replay_r1","replay_r2","replay_late"]' ;;
    query) run_saver_experiment query_smoke ../preflight/smoke4_questions '["replay_r2"]' ;;
    ground) run_saver_experiment ground search '["replay_search","replay_r1","replay_r2","replay_demand"]' ;;
    semantic) run_saver_experiment semantic same '["replay_s1","replay_s2"]' ;;
    late) run_saver_experiment late late '["replay_late"]' ;;
    combo)
        run_saver_experiment combo_smoke ../preflight/smoke4_questions '["replay_adaptive"]'
        run_saver_experiment combo search '["replay_adaptive"]' ;;
    report) "$py" -m scripts.savp_explore_report ;;
    all)
        for stage in prepare control smoke query ground semantic late missing combo report; do bash "$0" "$stage"; done ;;
    *) echo "Unknown phase $1" >&2; exit 2 ;;
esac
