# Kaggle job, round 2: regularisation against SST over-fitting (prompt-based FT + WiSE-FT base).
import glob, json, os, shutil, subprocess, statistics as st

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
src = os.path.dirname(glob.glob("/kaggle/input/**/advanced.py", recursive=True)[0])
work = "/kaggle/working/minllama"
shutil.copytree(src, work, dirs_exist_ok=True)
os.chdir(work)
OUT = "/kaggle/working/outputs"
os.makedirs(OUT, exist_ok=True)
RES = os.path.join(OUT, "results.jsonl")

def sh(cmd, log=None):
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("\n".join(l for l in p.stdout.splitlines() if "Warning" not in l and "torch.load" not in l)[-3000:], flush=True)
    if log:
        with open(os.path.join(OUT, log), "a") as f:
            f.write(f"$ {cmd}\n{p.stdout}\n")

sh("pip install -q sentencepiece")
if not os.path.exists("stories42M.pt"):
    sh("wget -q https://www.cs.cmu.edu/~vijayv/stories42M.pt")

BASE = "--task sst --mode finetune --head prompt --pool last_real --causal --wise --use_gpu"
CONFIGS = {
    "D_lr1e-5": "--lr 1e-5",
    "E_dropout0.1_rdrop1": "--llama_dropout 0.1 --rdrop 1.0",
    "F_lora16": "--lora_r 16 --lora_alpha 32 --lr 5e-4",
}
for name, flags in CONFIGS.items():
    for seed in [1337, 1, 2]:
        sh(f"python advanced.py {BASE} {flags} --seed {seed} --results_json {RES} "
           f"--write_outputs --out_dir runs/sst-{name}-{seed}", f"sst-{name}.log")

rows = [json.loads(l) for l in open(RES)]
lines = []
for name, flags in CONFIGS.items():
    sig = {"D_lr1e-5": (1e-5, 0.0, 0), "E_dropout0.1_rdrop1": (2e-5, 1.0, 0), "F_lora16": (5e-4, 0.0, 16)}[name]
    rs = [r for r in rows if (r["lr"], r["rdrop"], r["lora_r"]) == sig]
    if not rs:
        lines.append(f"sst {name}: no successful runs"); continue
    ms = lambda k: f"{st.mean(r[k] for r in rs):.3f} ({st.pstdev([r[k] for r in rs]):.3f})"
    lines.append(f"sst {name}: n={len(rs)} dev_ft {ms('dev_ft')} test_ft {ms('test_ft')} | final dev {ms('dev')} "
                 f"test {ms('test')} | alphas {[r['alpha'] for r in rs]} | dev/epoch "
                 f"{[[round(h['dev'], 3) for h in r['history']] for r in rs]}")
open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
shutil.copytree("runs", os.path.join(OUT, "runs"))
os.chdir("/kaggle/working")
shutil.rmtree(work)
