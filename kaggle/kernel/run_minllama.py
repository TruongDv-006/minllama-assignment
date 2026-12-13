# Kaggle job: runs the README's prompting and finetuning commands on GPU.
import glob, os, shutil, subprocess, sys

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # run_llama.test() loads a pickled checkpoint
src = os.path.dirname(glob.glob("/kaggle/input/**/run_llama.py", recursive=True)[0])
work = "/kaggle/working/minllama"
shutil.copytree(src, work, dirs_exist_ok=True)
os.chdir(work)
out_dir = "/kaggle/working/outputs"
os.makedirs(out_dir, exist_ok=True)

def sh(cmd, log=None):
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-6000:], flush=True)
    if log:
        open(os.path.join(out_dir, log), "w").write(p.stdout)
    if p.returncode != 0:
        print(f"FAILED ({p.returncode}): {cmd}", flush=True)
    return p.returncode

sh("nvidia-smi --query-gpu=name,memory.total --format=csv; python -c 'import torch;print(torch.__version__)'")
sh("pip install -q sentencepiece")
if not os.path.exists("stories42M.pt"):
    sh("wget -q https://www.cs.cmu.edu/~vijayv/stories42M.pt")
sh("python sanity_check.py && python rope_test.py && python optimizer_test.py", "tests.log")
sh("python run_llama.py --option generate --use_gpu", "generate.log")

cmds = {
    "sst-prompt": "python run_llama.py --option prompt --batch_size 10  --train data/sst-train.txt --dev data/sst-dev.txt --test data/sst-test.txt --label-names data/sst-label-mapping.json --dev_out sst-dev-prompting-output.txt --test_out sst-test-prompting-output.txt --use_gpu",
    "cfimdb-prompt": "python run_llama.py --option prompt --batch_size 10  --train data/cfimdb-train.txt --dev data/cfimdb-dev.txt --test data/cfimdb-test.txt --label-names data/cfimdb-label-mapping.json --dev_out cfimdb-dev-prompting-output.txt --test_out cfimdb-test-prompting-output.txt --use_gpu",
    "sst-finetune": "python run_llama.py --option finetune --epochs 5 --lr 2e-5 --batch_size 80  --train data/sst-train.txt --dev data/sst-dev.txt --test data/sst-test.txt --label-names data/sst-label-mapping.json --dev_out sst-dev-finetuning-output.txt --test_out sst-test-finetuning-output.txt --use_gpu",
    "cfimdb-finetune": "python run_llama.py --option finetune --epochs 5 --lr 2e-5 --batch_size 10  --train data/cfimdb-train.txt --dev data/cfimdb-dev.txt --test data/cfimdb-test.txt --label-names data/cfimdb-label-mapping.json --dev_out cfimdb-dev-finetuning-output.txt --test_out cfimdb-test-finetuning-output.txt --use_gpu",
}
for name, cmd in cmds.items():
    sh(f"TQDM_DISABLE=1 {cmd}", f"{name}.log")

for f in glob.glob("*-output.txt") + glob.glob("generated-sentence-temp-*.txt"):
    shutil.copy(f, out_dir)
shutil.rmtree(work)  # don't keep the 230MB+ checkpoints as kernel output
print("\nOutputs:", sorted(os.listdir(out_dir)))
