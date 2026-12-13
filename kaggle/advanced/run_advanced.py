# Kaggle job for the A+ experiments: zero-shot variants + finetuning ablations over 3 seeds.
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
    print("\n".join(l for l in p.stdout.splitlines() if "Warning" not in l and "torch.load" not in l)[-4000:], flush=True)
    if log:
        with open(os.path.join(OUT, log), "a") as f:
            f.write(f"$ {cmd}\n{p.stdout}\n")
    return p.returncode

sh("pip install -q sentencepiece")
if not os.path.exists("stories42M.pt"):
    sh("wget -q https://www.cs.cmu.edu/~vijayv/stories42M.pt")
sh("python sanity_check.py")

for task in ["sst", "cfimdb"]:
    sh(f"python advanced.py --task {task} --mode zeroshot --use_gpu --results_json {RES} "
       f"--write_outputs --out_dir runs/{task}-zeroshot", f"{task}-zeroshot.log")

CONFIGS = {
    "A_linear_nomask_lastpos": "--head linear --pool last_pos",
    "B_linear_causal_lastreal": "--head linear --pool last_real --causal",
    "C_prompt_causal_lastreal_wise": "--head prompt --pool last_real --causal --wise",
}
SEEDS = [1337, 1, 2]
for task in ["sst", "cfimdb"]:
    for name, flags in CONFIGS.items():
        for seed in SEEDS:
            sh(f"python advanced.py --task {task} --mode finetune {flags} --seed {seed} --use_gpu "
               f"--results_json {RES} --write_outputs --out_dir runs/{task}-{name}-{seed}",
               f"{task}-{name}.log")

# ---- summary + pick the best config per task by mean dev accuracy
rows = [json.loads(l) for l in open(RES)]
summary = {}
def key_of(r):
    for name, flags in CONFIGS.items():
        if r["head"] in flags and ("--causal" in flags) == r["causal"] and r["pool"] in flags:
            return name
for r in rows:
    if r["mode"] != "finetune":
        continue
    summary.setdefault(r["task"], {}).setdefault(key_of(r), []).append(r)
lines = []
for task, cfgs in summary.items():
    best = None
    for name, rs in cfgs.items():
        def ms(k):
            v = [r[k] for r in rs]
            return f"{st.mean(v):.3f} ({st.pstdev(v):.3f})"
        line = f"{task} {name}: n={len(rs)} dev_ft {ms('dev_ft')} test_ft {ms('test_ft')} | final dev {ms('dev')} test {ms('test')}"
        if "wise" in name:
            line += f" | alphas {[r['alpha'] for r in rs]}"
        lines.append(line)
        m = st.mean(r["dev"] for r in rs)
        if best is None or m > best[0]:
            best = (m, name)
    lines.append(f"BEST {task}: {best[1]}")
    for f in glob.glob(f"runs/{task}-{best[1]}-1337/*-advanced-output.txt"):
        shutil.copy(f, OUT)
for r in rows:
    if r["mode"] == "zeroshot":
        for n, v in r["results"].items():
            lines.append(f"{r['task']} zeroshot {n}: dev {v['dev']:.3f} test {v['test']:.3f}")
open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
shutil.copytree("runs", os.path.join(OUT, "runs"))
os.chdir("/kaggle/working")
shutil.rmtree(work)
print("Outputs:", sorted(os.listdir(OUT)))
