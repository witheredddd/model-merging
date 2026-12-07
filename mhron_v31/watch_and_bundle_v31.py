import json
import os
import subprocess
import time
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

WORK_DIR = "/root/autodl-tmp/mhron_v31"
PY = "/root/miniconda3/bin/python"

RUN_CMDS = {
    "j31_full_lor": [
        PY, "-u", "train_mhron31.py",
        "--mode", "joint4", "--geometry", "lorentz", "--geom_v31", "1", "--field_v31", "1",
        "--geom_dim", "2", "--num_quad", "256", "--rho_max_v31", "4.00",
        "--dir_init_mode", "native_kr_l2_bal", "--r0_cone", "0.5", "--mu_min", "0.1",
        "--steps", "1500", "--seed", "42", "--save_name", "j31_full_lor",
    ],
    "j31_full_euc": [
        PY, "-u", "train_mhron31.py",
        "--mode", "joint4", "--geometry", "euclidean", "--geom_v31", "1", "--field_v31", "1",
        "--geom_dim", "2", "--num_quad", "256", "--rho_max_v31", "4.00",
        "--dir_init_mode", "native_kr_l2_bal", "--r0_cone", "0.5", "--mu_min", "0.1",
        "--steps", "1500", "--seed", "42", "--save_name", "j31_full_euc",
    ],
    "j31_geo_lor": [
        PY, "-u", "train_mhron31.py",
        "--mode", "joint4", "--geometry", "lorentz", "--geom_v31", "1", "--field_v31", "0",
        "--geom_dim", "2", "--num_quad", "256", "--rho_max_v31", "4.00",
        "--dir_init_mode", "native_kr_l2_bal", "--r0_cone", "0.5", "--mu_min", "0.1",
        "--steps", "1500", "--seed", "42", "--save_name", "j31_geo_lor",
    ],
}


def _gpu_env() -> dict:
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def _is_valid_json(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as fp:
            json.load(fp)
        return True
    except Exception:
        return False


def main() -> None:
    os.chdir(WORK_DIR)
    os.makedirs("logs", exist_ok=True)
    with open(os.path.join(WORK_DIR, "logs", "watcher.pid"), "w", encoding="utf-8") as pfp:
        pfp.write(f"{os.getpid()}\n")
    done_flag = os.path.join(WORK_DIR, "logs", "formal_v31.done")
    bundle_done = os.path.join(WORK_DIR, "logs", "server_bundle.done")
    if os.path.exists(bundle_done):
        os.remove(bundle_done)

    print("[Watcher] Started CPU failsafe watcher, polling logs/formal_v31.done every 60s.", flush=True)
    while not os.path.exists(done_flag):
        time.sleep(60)

    print(f"[Watcher] Detected {done_flag}, verifying completeness...", flush=True)
    gpu_env = _gpu_env()

    for tag, cmd in RUN_CMDS.items():
        ckpt_last = os.path.join(WORK_DIR, "checkpoints", f"{tag}_last.pt")
        if not os.path.exists(ckpt_last):
            print(f"[Watcher] Missing {ckpt_last}; running fallback training for {tag}...", flush=True)
            log_path = os.path.join(WORK_DIR, "logs", f"{tag}.log")
            with open(log_path, "a", encoding="utf-8") as lf:
                rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=gpu_env)
            print(f"[Watcher] Fallback {tag} finished rc={rc}", flush=True)

    eval_out = os.path.join(WORK_DIR, "results", "final_eval_mhron31.json")
    if not _is_valid_json(eval_out):
        print(f"[Watcher] Missing/invalid {eval_out}; running fallback eval_final_mhron31.py...", flush=True)
        eval_log = os.path.join(WORK_DIR, "logs", "eval_final_v31.log")
        with open(eval_log, "a", encoding="utf-8") as lf:
            rc = subprocess.call(
                [PY, "-u", "eval_final_mhron31.py", "--out", "results/final_eval_mhron31.json"],
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=gpu_env,
            )
        print(f"[Watcher] Fallback eval_final_mhron31.py finished rc={rc}", flush=True)

    viz_stats = os.path.join(WORK_DIR, "results", "structure_viz_stats_mhron31.json")
    viz_script = os.path.join(WORK_DIR, "visualize_mhron31_structure.py")
    if os.path.exists(viz_script) and not _is_valid_json(viz_stats):
        print("[Watcher] Generating 6 structural visualizations via visualize_mhron31_structure.py...", flush=True)
        viz_log = os.path.join(WORK_DIR, "logs", "viz_structure_v31.log")
        with open(viz_log, "a", encoding="utf-8") as lf:
            rc_v = subprocess.call(
                [PY, "-u", "visualize_mhron31_structure.py", "--out_dir", "figs", "--stats_out", "results/structure_viz_stats_mhron31.json"],
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=gpu_env,
            )
        print(f"[Watcher] visualize_mhron31_structure.py finished rc={rc_v}", flush=True)

    bundle_path = os.path.join(WORK_DIR, "mhron31_formal_server_bundle.zip")
    tmp_bundle = bundle_path + ".tmp"
    with zipfile.ZipFile(tmp_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(WORK_DIR)):
            if fn.endswith((".py", ".sh")) and os.path.isfile(os.path.join(WORK_DIR, fn)):
                zf.write(os.path.join(WORK_DIR, fn), arcname=fn)
        for sub in ("results", "logs", "figs"):
            subdir = os.path.join(WORK_DIR, sub)
            if os.path.isdir(subdir):
                for fn in sorted(os.listdir(subdir)):
                    fpath = os.path.join(subdir, fn)
                    if os.path.isfile(fpath):
                        if sub == "results" and not (fn.endswith(".json") or fn.endswith(".txt")):
                            continue
                        if sub == "figs" and not fn.endswith(".png"):
                            continue
                        zf.write(fpath, arcname=f"{sub}/{fn}")

    with zipfile.ZipFile(tmp_bundle, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Zip integrity check failed on {bad}")
        n_files = len(zf.namelist())
    os.replace(tmp_bundle, bundle_path)

    with open(bundle_done, "w", encoding="utf-8") as fp:
        fp.write(f"BUNDLE_OK files={n_files} size={os.path.getsize(bundle_path)}\n")
    print(f"[Watcher] Packed {bundle_path} ({n_files} files). Done.", flush=True)


if __name__ == "__main__":
    main()
