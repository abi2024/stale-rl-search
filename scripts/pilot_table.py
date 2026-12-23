"""Prints the verification table for results/v2_pilot (verbatim values from result.json and train_metrics.jsonl)."""
import glob, json, os
for d in sorted(glob.glob("results/v2_pilot/*/")):
    r = json.load(open(d + "result.json")); c = r["curve"]; g = r["config"]
    print("==", os.path.basename(d[:-1]), "| minutes %.1f" % r["train_minutes"], "| groups", r["n_groups"], "| best", r["best_tune"].get("update"),
          "| commit", g["git_commit"], "strict_limit", g["strict_limit"], g["group_sampling"], g["loss_kwargs"], g["lr"])
    for k in ("em", "f1", "searches_per_q", "gold_found_share"):
        print("  ", k, [round(x[k], 2) for x in c])
    m = [json.loads(l) for l in open(d + "train_metrics.jsonl")]
    for u in (10, 60, 120):
        x = m[u - 1]; assert x["update"] == u
        print("   u%d" % u, {k: float("%.4g" % x[k]) for k in ("tok_kl_k3", "seq_kl_pos", "seq_kl_neg", "clip_frac_pos_hi", "clip_frac_neg_lo", "grad_norm", "loss")})
    print("   max over run", {k: float("%.4g" % max(x[k] for x in m)) for k in ("tok_kl_k3", "grad_norm")}, "tok_len", round(m[-1]["tok_len_pos"], 1), round(m[-1]["tok_len_neg"], 1))
