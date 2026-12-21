cd /workspace/stale-rl-search
export HF_HOME=/workspace/hf
while ! grep -q ALLDONE logs/smoke.status 2>/dev/null; do sleep 5; done
if grep -q FAILED logs/smoke.status; then echo "smoke failed, chain not started" > logs/chain.status; exit 1; fi
python scripts/prep_data.py --n_train 3000 > logs/prep3000.log 2>&1 || { echo "prep failed" > logs/chain.status; exit 1; }
bash scripts/run_chain.sh frozen lrcheck main seed1 seed2
