"""
Advanced experiments on top of the Min-Llama assignment (A+ part).

Nothing here changes the behaviour of run_llama.py; it is a separate entry point that
reuses the hand-written Llama, RoPE, AdamW and tokenizer.

Ideas implemented (see report for details and references):
  1. Principled zero-shot inference
     * causal attention mask (the model was pretrained as a causal LM),
     * read the prediction at the last *real* token instead of a right-padding position,
     * no dangling whitespace token at the end of the prompt,
     * calibration of the label distribution:
         - contextual calibration with content-free inputs (Zhao et al., 2021),
         - batch calibration with the mean label distribution of the unlabeled
           evaluation inputs (Zhou et al., 2023).
  2. Better finetuning
     * causal mask + last-real-token pooling for the linear classification head,
     * prompt-based finetuning: the input is wrapped in the zero-shot prompt and the
       classifier is initialised from the LM-head rows of the label words
       (Gao et al., 2021 "LM-BFF"), so finetuning starts from the zero-shot classifier,
     * WiSE-FT weight-space ensembling between the zero-shot and the finetuned model
       (Wortsman et al., 2022), with the mixing coefficient chosen on dev.
     * regularisers against over-fitting: transformer dropout + R-Drop (Liang et al., 2021),
       weight decay, and LoRA parameter-efficient finetuning (Hu et al., 2021).

Usage examples:
  python advanced.py --task sst --mode zeroshot --use_gpu
  python advanced.py --task sst --mode finetune --head prompt --causal --wise --use_gpu
"""
import argparse
import copy
import json
import os
import random
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama import load_pretrained
from optimizer import AdamW
from tokenizer import Tokenizer

TASKS = {
    "sst": dict(train="data/sst-train.txt", dev="data/sst-dev.txt", test="data/sst-test.txt",
                labels="data/sst-label-mapping.json", batch_size=80),
    "cfimdb": dict(train="data/cfimdb-train.txt", dev="data/cfimdb-dev.txt", test="data/cfimdb-test.txt",
                   labels="data/cfimdb-label-mapping.json", batch_size=10),
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_data(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            label, sent = line.split(" ||| ")
            data.append((sent.strip(), int(label.strip())))
    return data


def prompt_template(label_names: List[str]) -> str:
    if len(label_names) == 2:
        names = " or ".join(label_names)
    else:
        names = ", ".join(label_names[:-1]) + ", or " + label_names[-1]
    # Same wording as run_llama.py, but without the trailing space (which the tokenizer
    # turns into a lone "▁" token that never precedes a word during pretraining).
    return f"Is this movie {names}? This movie is"


class Encoder:
    """Tokenizes (text [+ prompt]) into BOS + tokens, truncating the text so it fits."""

    def __init__(self, tokenizer: Tokenizer, max_len: int, template: Optional[str]):
        self.tok = tokenizer
        self.max_len = max_len
        self.template_ids = tokenizer.encode(template, bos=False, eos=False) if template else []

    def __call__(self, text: str) -> List[int]:
        text_ids = self.tok.encode(text, bos=False, eos=False)
        budget = self.max_len - 1 - len(self.template_ids)
        text_ids = text_ids[:budget]
        return [self.tok.bos_id] + text_ids + self.template_ids


def batches(examples, encoder: Encoder, batch_size: int, pad_id: int, shuffle: bool, device):
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [examples[j] for j in order[i:i + batch_size]]
        ids = [encoder(s) for s, _ in chunk]
        lengths = torch.tensor([len(x) for x in ids])
        width = int(lengths.max())
        padded = torch.full((len(ids), width), pad_id, dtype=torch.long)
        for k, x in enumerate(ids):
            padded[k, :len(x)] = torch.tensor(x)
        labels = torch.tensor([y for _, y in chunk])
        yield padded.to(device), (lengths - 1).to(device), labels.to(device), [s for s, _ in chunk]


def set_causal(llama, causal: bool):
    for layer in llama.layers:
        layer.attention.use_causal_mask = causal


class Classifier(nn.Module):
    """
    head="linear": dropout + randomly initialised linear layer on a pooled hidden state
                   (the assignment's LlamaEmbeddingClassifier).
    head="prompt": logits = h W_v^T + b, where W_v are the LM-head rows of the label words.
                   With W_v frozen at init and b=0 this *is* the zero-shot classifier.
    pool="last_real": hidden state of the last non-pad token; pool="last_pos": position -1
                   (what the original code does with right padding).
    """

    def __init__(self, llama, num_labels: int, head: str, pool: str, label_ids: List[int], dropout: float):
        super().__init__()
        self.llama = llama
        self.head = head
        self.pool = pool
        self.dropout = nn.Dropout(dropout)
        dim = llama.params.dim
        if head == "linear":
            self.classifier_head = nn.Linear(dim, num_labels)
        else:
            w = llama.output.weight.detach()[label_ids].clone()
            self.label_weight = nn.Parameter(w)
            self.label_bias = nn.Parameter(torch.zeros(num_labels))

    def forward(self, ids, last_idx):
        _, h = self.llama(ids)
        if self.pool == "last_real":
            pooled = h[torch.arange(h.size(0), device=h.device), last_idx]
        else:
            pooled = h[:, -1, :]
        if self.head == "linear":
            return F.log_softmax(self.classifier_head(self.dropout(pooled)), dim=-1)
        # No dropout on the prompt head: it would perturb the pretrained LM-head geometry.
        return F.log_softmax(pooled @ self.label_weight.t() + self.label_bias, dim=-1)


@torch.no_grad()
def predict(model, examples, encoder, batch_size, pad_id, device):
    model.eval()
    logps, golds, sents = [], [], []
    for ids, last, y, s in batches(examples, encoder, batch_size, pad_id, False, device):
        logps.append(model(ids, last).float().cpu())
        golds.append(y.cpu())
        sents += s
    return torch.cat(logps), torch.cat(golds), sents


def accuracy(logp, gold):
    return (logp.argmax(-1) == gold).float().mean().item()


def write_predictions(path, preds, sents):
    with open(path, "w", encoding="utf-8") as f:
        for p, s in zip(preds, sents):
            f.write(f"{p} ||| {s}\n")


# ---------------------------------------------------------------------------------------
# Zero-shot
# ---------------------------------------------------------------------------------------
@torch.no_grad()
def zero_shot_label_logprobs(llama, examples, encoder, label_ids, pool, batch_size, pad_id, device):
    """log P(label word | prompt) at the pooled position, renormalised over the label set."""
    llama.eval()
    out, golds, sents = [], [], []
    for ids, last, y, s in batches(examples, encoder, batch_size, pad_id, False, device):
        _, h = llama(ids)
        pooled = h[torch.arange(h.size(0), device=device), last] if pool == "last_real" else h[:, -1, :]
        logits = llama.output(pooled).float()
        out.append(F.log_softmax(logits[:, label_ids], dim=-1).cpu())
        golds.append(y.cpu())
        sents += s
    return torch.cat(out), torch.cat(golds), sents


def calibrate(logp, prior_logp):
    """Divide the label distribution by a prior (in log space) and renormalise."""
    return F.log_softmax(logp - prior_logp, dim=-1)


def run_zeroshot(args, cfg, label_names, tokenizer, device):
    llama = load_pretrained(args.pretrained_model_path).to(device)
    label_ids = []
    for name in label_names:
        ids = tokenizer.encode(name, bos=False, eos=False)
        assert len(ids) == 1, f"label {name} is not a single token: {ids}"
        label_ids.append(ids[0])
    template = prompt_template(label_names)
    dev, test = read_data(cfg["dev"]), read_data(cfg["test"])
    bs = 10
    pad = tokenizer.pad_id

    variants = {}
    # (name, causal, pool, prompt string) -- the first row reproduces run_llama.py's prompting.
    settings = [
        ("original (no mask, pos -1, trailing space)", False, "last_pos", template + " "),
        ("+ causal mask", True, "last_pos", template + " "),
        ("+ causal mask + last real token", True, "last_real", template + " "),
        ("+ causal mask + last real token + no trailing space", True, "last_real", template),
    ]
    results = {}
    for name, causal, pool, tmpl in settings:
        set_causal(llama, causal)
        enc = Encoder(tokenizer, llama.params.max_seq_len, tmpl)
        dlp, dgold, dsents = zero_shot_label_logprobs(llama, dev, enc, label_ids, pool, bs, pad, device)
        tlp, tgold, tsents = zero_shot_label_logprobs(llama, test, enc, label_ids, pool, bs, pad, device)
        variants[name] = (dlp, tlp, dsents, tsents)
        results[name] = dict(dev=accuracy(dlp, dgold), test=accuracy(tlp, tgold))
        print(f"[zeroshot] {name}: dev {results[name]['dev']:.3f} test {results[name]['test']:.3f}", flush=True)

    # Calibrations on top of the best principled setting (last row).
    best_name, causal, pool, tmpl = settings[-1]
    set_causal(llama, causal)
    dlp, tlp, dsents, tsents = variants[best_name]
    dgold = torch.tensor([y for _, y in dev])
    tgold = torch.tensor([y for _, y in test])

    # Contextual calibration: average label distribution for content-free inputs.
    enc = Encoder(tokenizer, llama.params.max_seq_len, tmpl)
    cf = [("N/A", 0), ("", 0), ("[MASK]", 0)]
    cf_lp, _, _ = zero_shot_label_logprobs(llama, cf, enc, label_ids, pool, bs, pad, device)
    cf_prior = torch.logsumexp(cf_lp, dim=0) - np.log(len(cf))
    name = "+ contextual calibration (content-free inputs)"
    results[name] = dict(dev=accuracy(calibrate(dlp, cf_prior), dgold),
                         test=accuracy(calibrate(tlp, cf_prior), tgold))
    variants[name] = (calibrate(dlp, cf_prior), calibrate(tlp, cf_prior), dsents, tsents)
    print(f"[zeroshot] {name}: dev {results[name]['dev']:.3f} test {results[name]['test']:.3f}", flush=True)

    # Batch calibration: mean label distribution over the (unlabeled) inputs of each split.
    def bc(lp):
        return calibrate(lp, torch.logsumexp(lp, dim=0) - np.log(lp.size(0)))
    name = "+ batch calibration (unlabeled eval inputs)"
    results[name] = dict(dev=accuracy(bc(dlp), dgold), test=accuracy(bc(tlp), tgold))
    variants[name] = (bc(dlp), bc(tlp), dsents, tsents)
    print(f"[zeroshot] {name}: dev {results[name]['dev']:.3f} test {results[name]['test']:.3f}", flush=True)

    return results, variants


# ---------------------------------------------------------------------------------------
# Finetuning
# ---------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x with W frozen, A ~ Kaiming-uniform, B = 0 (Hu et al., 2021).
    B = 0 means the wrapped model starts out identical to the pretrained one."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


LORA_TARGETS = ["compute_query", "compute_key", "compute_value", "compute_output", "w1", "w2", "w3"]


def add_lora(llama, r: int, alpha: float):
    for p in llama.parameters():
        p.requires_grad = False
    for layer in llama.layers:
        for parent in (layer.attention, layer.feed_forward):
            for name in LORA_TARGETS:
                if hasattr(parent, name):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))


def run_finetune(args, cfg, label_names, tokenizer, device):
    seed_everything(args.seed)
    llama = load_pretrained(args.pretrained_model_path)
    set_causal(llama, args.causal)
    if args.llama_dropout > 0:  # the checkpoint was trained with dropout 0.0
        for m in llama.modules():
            if isinstance(m, nn.Dropout):
                m.p = args.llama_dropout
    if args.lora_r > 0:
        add_lora(llama, args.lora_r, args.lora_alpha)
    label_ids = [tokenizer.encode(n, bos=False, eos=False)[0] for n in label_names]
    template = prompt_template(label_names) if args.head == "prompt" else None
    enc = Encoder(tokenizer, llama.params.max_seq_len, template)
    model = Classifier(llama, len(label_names), args.head, args.pool, label_ids, args.hidden_dropout_prob).to(device)
    theta0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train, dev, test = read_data(cfg["train"]), read_data(cfg["dev"]), read_data(cfg["test"])
    if args.limit:  # quick smoke tests only
        train, dev, test = train[:args.limit], dev[:args.limit], test[:args.limit]
    bs = args.batch_size or cfg["batch_size"]
    pad = tokenizer.pad_id
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in trainable):,}", flush=True)
    opt = AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    best_dev, best_state, history = -1.0, None, []
    for epoch in range(args.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for ids, last, y, _ in batches(train, enc, bs, pad, True, device):
            opt.zero_grad()
            logp = model(ids, last)
            loss = F.nll_loss(logp, y, reduction="sum") / bs
            if args.rdrop > 0:
                # R-Drop (Liang et al., 2021): a second pass with a different dropout mask and a
                # symmetric KL term that keeps the two predictive distributions consistent.
                logp2 = model(ids, last)
                loss = 0.5 * (loss + F.nll_loss(logp2, y, reduction="sum") / bs)
                kl = 0.5 * (F.kl_div(logp2, logp, log_target=True, reduction="batchmean")
                            + F.kl_div(logp, logp2, log_target=True, reduction="batchmean"))
                loss = loss + args.rdrop * kl
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
        dlp, dgold, _ = predict(model, dev, enc, bs, pad, device)
        dev_acc = accuracy(dlp, dgold)
        history.append(dict(epoch=epoch, loss=total / n, dev=dev_acc, sec=time.time() - t0))
        print(f"[finetune seed {args.seed}] epoch {epoch}: loss {total / n:.3f} dev {dev_acc:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if dev_acc > best_dev:
            best_dev = dev_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    result = dict(history=history, alpha=1.0)
    dlp, dgold, _ = predict(model, dev, enc, bs, pad, device)
    tlp, tgold, _ = predict(model, test, enc, bs, pad, device)
    result.update(dev_ft=accuracy(dlp, dgold), test_ft=accuracy(tlp, tgold))

    if args.wise:
        # WiSE-FT: theta = (1 - a) * theta_zero_shot + a * theta_finetuned, a chosen on dev.
        best = (-1.0, 1.0)
        grid = []
        for a in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            mixed = {k: (1 - a) * theta0[k].float() + a * best_state[k].float() for k in best_state}
            model.load_state_dict(mixed)
            acc = accuracy(*predict(model, dev, enc, bs, pad, device)[:2])
            grid.append(dict(alpha=a, dev=acc))
            print(f"[wise-ft] alpha {a:.1f}: dev {acc:.3f}", flush=True)
            if acc > best[0]:
                best = (acc, a)
        a = best[1]
        model.load_state_dict({k: (1 - a) * theta0[k].float() + a * best_state[k].float() for k in best_state})
        result.update(alpha=a, wise_grid=grid)

    dlp, dgold, dsents = predict(model, dev, enc, bs, pad, device)
    tlp, tgold, tsents = predict(model, test, enc, bs, pad, device)
    result.update(dev=accuracy(dlp, dgold), test=accuracy(tlp, tgold))
    print(f"[finetune seed {args.seed}] final: dev {result['dev']:.3f} test {result['test']:.3f} "
          f"(alpha {result['alpha']})", flush=True)
    return result, (dlp, tlp, dsents, tsents)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--mode", choices=["zeroshot", "finetune"], required=True)
    p.add_argument("--pretrained-model-path", default="stories42M.pt")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=None, help="default: 80 for sst, 10 for cfimdb")
    p.add_argument("--hidden_dropout_prob", type=float, default=0.3)
    p.add_argument("--head", choices=["linear", "prompt"], default="prompt")
    p.add_argument("--pool", choices=["last_real", "last_pos"], default="last_real")
    p.add_argument("--causal", action="store_true", help="use a causal attention mask")
    p.add_argument("--wise", action="store_true", help="WiSE-FT interpolation (prompt head only)")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--llama_dropout", type=float, default=0.0, help="dropout inside the transformer")
    p.add_argument("--rdrop", type=float, default=0.0, help="R-Drop KL weight (needs --llama_dropout > 0)")
    p.add_argument("--lora_r", type=int, default=0, help="LoRA rank; 0 = full finetuning")
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--zeroshot_variant", default="+ batch calibration (unlabeled eval inputs)")
    p.add_argument("--write_outputs", action="store_true", help="write <task>-{dev,test}-advanced-output.txt")
    p.add_argument("--out_dir", default=".", help="directory for the advanced output files")
    p.add_argument("--results_json", default=None, help="append a JSON line with the results here")
    p.add_argument("--limit", type=int, default=None, help="debug: use only the first N examples of each split")
    p.add_argument("--use_gpu", action="store_true")
    return p.parse_args()


def main():
    args = get_args()
    assert not (args.wise and args.head != "prompt"), "WiSE-FT needs a zero-shot model, i.e. --head prompt"
    assert not (args.rdrop > 0 and args.llama_dropout == 0), "R-Drop needs --llama_dropout > 0"
    cfg = TASKS[args.task]
    device = torch.device("cuda" if args.use_gpu else "cpu")
    tokenizer = Tokenizer(None)
    label_names = json.load(open(cfg["labels"]))
    print(f"args: {vars(args)}", flush=True)

    if args.mode == "zeroshot":
        results, variants = run_zeroshot(args, cfg, label_names, tokenizer, device)
        chosen = variants[args.zeroshot_variant]
        record = dict(task=args.task, mode="zeroshot", results=results, chosen=args.zeroshot_variant)
    else:
        result, chosen = run_finetune(args, cfg, label_names, tokenizer, device)
        record = dict(task=args.task, mode="finetune", head=args.head, pool=args.pool, causal=args.causal,
                      wise=args.wise, seed=args.seed, lr=args.lr, epochs=args.epochs,
                      weight_decay=args.weight_decay, llama_dropout=args.llama_dropout, rdrop=args.rdrop,
                      lora_r=args.lora_r, lora_alpha=args.lora_alpha, **result)

    if args.write_outputs:
        dlp, tlp, dsents, tsents = chosen
        os.makedirs(args.out_dir, exist_ok=True)
        write_predictions(os.path.join(args.out_dir, f"{args.task}-dev-advanced-output.txt"), dlp.argmax(-1).tolist(), dsents)
        write_predictions(os.path.join(args.out_dir, f"{args.task}-test-advanced-output.txt"), tlp.argmax(-1).tolist(), tsents)
        print(f"wrote {args.task}-{{dev,test}}-advanced-output.txt", flush=True)
    if args.results_json:
        with open(args.results_json, "a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
