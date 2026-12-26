"""
Make backend/ai/chooser.npz, the small network that chooses which function answers a question, and which task of the
program it is about.

    pip install torch transformers scipy
    python train.py check         train without one writer and measure on their questions, for each writer
    python train.py make          train on all the questions and write the file
    python train.py check-tasks   the same two for the tasks alone: the choice of the function stays as it is
    python train.py make-tasks
    python train.py measure       how well the file does on questions_a.json, tasks_a.json and tasks_b.json

The settings below were chosen with the two checks. The files of the tests are never trained on.
"""

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "backend"))

from ai import chooser, howto  # noqa: E402

MODEL = "hotchpotch/bekko-embedding-v1-a25m"
EPOCHS, RATE, BATCH = 9, 1e-4, 32
FOLDS = 5                               # the writers left out at a time are a fifth of them
OTHER = "other"                         # in the files with tasks: a question about something else
FUNCTIONS = ("list_values identify_peaks describe_sample compare_material check_fit describe_maps show_map "
             "describe_groups show_spectrum describe_data find_papers write_summary explain_word none").split()
# What the second choice is between: the functions stand next to the tasks, so that it learns what tells them apart.
TASKS = [*howto.TASKS, OTHER, *(name for name in FUNCTIONS if name != "none")]
OWN, TASK_EPOCHS, TASK_RATE = 5, 6, 4e-4     # of the tasks: how many of the last layers they have for themselves
WEIGHT = 0.3                            # what a question that one of the functions answers counts among those of the tasks


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def key(text):
    """The same for questions that differ in their marks or capitals only."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def test(name, of="questions", names=FUNCTIONS):
    """The questions of a test, and the numbers of the functions that answer each, or of the tasks each is about."""
    cases = json.loads((HERE / f"{of}_{name}.json").read_text("utf-8"))
    return [case["q"] for case in cases], [[names.index(one) for one in case["ok"]] for case in cases]


def questions():
    """(question, number of its function, writer), without repetitions and without those of the tests."""
    seen = {"", *(key(text) for name in "ab" for text in test(name)[0])}
    found = []
    for file in sorted((HERE / "questions").glob("[!.]*.json")):
        for function, texts in json.loads(file.read_text("utf-8")).items():
            for text in texts:
                if key(text) not in seen:
                    seen.add(key(text))
                    found.append((text.strip(), FUNCTIONS.index(function), file.stem))
    return found


def tasks():
    """(question, the numbers of its tasks or of its function, weight, writer), without those of the tests."""
    seen = {"", *(key(text) for file in HERE.glob("tasks_[a-z].json") for text in test(file.stem[-1], "tasks", TASKS)[0])}
    found = []

    def add(text, names, weight, writer):
        if key(text) not in seen:
            seen.add(key(text))
            found.append((text.strip(), [TASKS.index(name) for name in names], weight, writer))

    for file in sorted((HERE / "tasks").glob("[!.]*.json")):
        written = json.loads(file.read_text("utf-8"))
        for text, names in written.pop("several", ()):
            add(text, names, 1, file.stem)
        for name, texts in written.items():
            for text in texts:
                add(text, [name], 1, file.stem)
    for text, function, writer in questions():
        if FUNCTIONS[function] != "none":
            add(text, [FUNCTIONS[function]], WEIGHT, f"questions/{writer}")
    return found


def as_typed(text):
    """The question as somebody in a hurry types it: without accents or its last mark, with a slip."""
    if random.random() < 0.3:
        text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    if random.random() < 0.3:
        text = text.rstrip(" ?!.")
    if random.random() < 0.3 and len(text) > 8:
        i = random.randrange(1, len(text) - 2)
        text = random.choice([text[:i] + text[i + 1:], text[:i] + text[i + 1] + text[i] + text[i + 2:], text[:i + 1] + text[i:]])
    return text


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------

def european(piece):
    return all(c == "▁" or ord(c) < 128 or unicodedata.name(c, "").startswith(("LATIN", "GREEK"))
               or unicodedata.category(c)[0] in "PSN" and ord(c) < 0x2300 for c in piece)


def vocabulary(folder):
    """The pieces that stay, the merges between them, and their rows in the table of the model."""
    model = json.loads((folder / "tokenizer.json").read_text("utf-8"))["model"]
    number = model["vocab"]
    stay = [piece for piece, i in sorted(number.items(), key=lambda item: item[1])
            if piece in ("<bos>", "<eos>") or re.fullmatch(r"<0x[0-9A-F]{2}>", piece)
            or len(piece) == 1 and piece.isprintable() and piece == piece.lower() and european(piece)
            or piece == piece.lower() and european(piece) and not re.search(r"\s|▁▁|^<|[{}\[\]\\]", piece)]
    place = {piece: i for i, piece in enumerate(stay)}
    merges = [(place[a], place[b]) for a, b in model["merges"] if a in place and b in place and a + b in place]
    return stay, np.array(merges, dtype=np.uint32), [number[piece] for piece in stay]


def network(folder):
    import torch
    from transformers import AutoModel

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stay, self.merges, rows = vocabulary(folder)
            self.pieces = chooser.Pieces(self.stay, self.merges)
            self.body = AutoModel.from_pretrained(folder, dtype=torch.float32, attn_implementation="sdpa")
            words = self.body.embeddings.tok_embeddings.weight.data[rows].clone()
            self.body.embeddings.tok_embeddings = torch.nn.Embedding.from_pretrained(words, freeze=False)
            self.drop, self.choice = torch.nn.Dropout(0.1), torch.nn.Linear(words.shape[1], len(FUNCTIONS))

        def forward(self, texts):
            rows = [torch.tensor(self.pieces(text)) for text in texts]
            pad = lambda items: torch.nn.utils.rnn.pad_sequence(items, batch_first=True).to(self.choice.weight.device)
            mask = pad([torch.ones(len(row)) for row in rows])
            seen = self.body(input_ids=pad(rows), attention_mask=mask.long()).last_hidden_state
            return self.choice(self.drop((seen * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)))

    return Net().to(device())


def task_network():
    """The network in the file, with a second line of its last layers that learns the tasks."""
    import torch
    from torch.nn import Module, ModuleList, Parameter, functional

    with np.load(chooser.FILE) as file:
        parts = {name: file[name] for name in file.files}
    pieces = chooser.Pieces(parts["tokens"].tobytes().decode().split("\n"), parts["merges"])
    layers = chooser.Network(parts).layers
    norm = lambda x, weight: functional.layer_norm(x, x.shape[-1:]) * weight

    def table(name):
        return torch.tensor(parts[name].astype(np.float32) * parts[f"{name}.scale"][:, None] if f"{name}.scale" in parts else parts[name])

    class Layer(Module):                    # as in ai/chooser.py, for many questions at once
        def __init__(self, i):
            super().__init__()
            self.i = i
            for name in ("attention_norm", "qkv", "attention_out", "mlp_norm", "mlp_in", "mlp_out"):
                if f"{i}.{name}" in parts:
                    setattr(self, name, Parameter(table(f"{i}.{name}")))

        def forward(self, x, words, cos, sin):
            many, n, width = x.shape
            size = width // chooser.HEADS
            turn = lambda v: v * cos + torch.cat([-v[..., size // 2:], v[..., :size // 2]], -1) * sin
            h = norm(x, self.attention_norm) if self.i else x
            q, k, v = (h @ self.qkv.T).view(many, n, 3, chooser.HEADS, size).permute(2, 0, 3, 1, 4)
            seen, place = words[:, None, None, :], torch.arange(n, device=x.device)
            if self.i % 3:
                seen = seen & ((place[:, None] - place).abs() <= chooser.WINDOW)
            x = x + functional.scaled_dot_product_attention(turn(q), turn(k), v, seen).transpose(1, 2).reshape(x.shape) @ self.attention_out.T
            h, gate = (norm(x, self.mlp_norm) @ self.mlp_in.T).chunk(2, -1)
            return x + (functional.gelu(h) * gate) @ self.mlp_out.T

    class Net(Module):
        def __init__(self):
            super().__init__()
            self.words = Parameter(norm(table("words"), table("words_norm")), requires_grad=False)
            self.shared = ModuleList(Layer(i) for i in range(layers - OWN)).requires_grad_(False)
            self.own = ModuleList(Layer(i) for i in range(layers - OWN, layers))
            self.last_norm = Parameter(table("last_norm"))
            self.drop, self.choice = torch.nn.Dropout(0.1), torch.nn.Linear(self.words.shape[1], len(TASKS))

        def forward(self, texts):
            rows = [torch.tensor(pieces(text)) for text in texts]
            pad = lambda items: torch.nn.utils.rnn.pad_sequence(items, batch_first=True).to(self.words.device)
            words, x = pad([torch.ones(len(row), dtype=bool) for row in rows]), self.words[pad(rows)]
            size, place = x.shape[2] // chooser.HEADS, torch.arange(x.shape[1])[:, None]
            angle = (place / chooser.THETA ** (torch.arange(0, size, 2) / size)).to(x.device).repeat(1, 2)
            for layer in (*self.shared, *self.own):
                x = layer(x, words, angle.cos(), angle.sin())
            return self.choice(self.drop((norm(x, self.last_norm) * words[..., None]).sum(1) / words.sum(1, keepdim=True)))

    return Net().to(device())


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def train(build, texts, target, weight, epochs, rate, seed):
    """``target``: (question, choice), what each question should get. ``weight``: what each question counts."""
    import torch
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    net = build()
    target, weight = torch.tensor(target, dtype=torch.float32), torch.tensor(weight, dtype=torch.float32)
    body = [(p, p.dim() == 1 or "tok_embeddings" in name) for name, p in net.named_parameters() if p.requires_grad and "choice" not in name]
    groups = [{"params": [p for p, flat in body if not flat], "lr": rate, "weight_decay": 0.01},
              {"params": [p for p, flat in body if flat], "lr": rate, "weight_decay": 0},
              {"params": net.choice.parameters(), "lr": 20 * rate, "weight_decay": 0.01}]
    optimizer = torch.optim.AdamW(groups)
    batches = len(texts) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], total_steps=epochs * batches + 1,
                                                   pct_start=0.1, anneal_strategy="linear")
    net.train()
    for _ in range(epochs):
        for batch in np.random.permutation(len(texts))[:batches * BATCH].reshape(batches, BATCH):
            answer = net([as_typed(texts[i]) for i in batch])
            wanted, counts = target[batch].to(answer.device), weight[batch].to(answer.device)
            loss = torch.nn.functional.cross_entropy(answer, wanted, label_smoothing=0.1, reduction="none")
            optimizer.zero_grad()
            ((loss * counts).sum() / counts.sum()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
    return net.eval()


def train_functions(folder, texts, functions, seed):
    return train(lambda: network(folder), texts, np.eye(len(FUNCTIONS))[list(functions)], np.ones(len(texts)), EPOCHS, RATE, seed)


def train_tasks(texts, right, weight, seed):
    target = np.array([np.eye(len(TASKS))[names].mean(axis=0) for names in right])
    return train(task_network, texts, target, weight, TASK_EPOCHS, TASK_RATE, seed)


def answers(net, texts):
    """(question, function or task): the probabilities."""
    import torch
    with torch.no_grad():
        return np.concatenate([net(texts[i:i + 64]).softmax(-1).cpu().numpy() for i in range(0, len(texts), 64)])


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------

def write(net, file):
    """Matrices in 8 bits, with one factor per row; the rest as it is."""
    names = {"embeddings.tok_embeddings": "words", "embeddings.norm": "words_norm", "final_norm": "last_norm",
             "attn_norm": "attention_norm", "attn.Wqkv": "qkv", "attn.Wo": "attention_out", "mlp_norm": "mlp_norm",
             "mlp.Wi": "mlp_in", "mlp.Wo": "mlp_out"}
    parts = {"choice_bias": net.choice.bias, "choice": net.choice.weight}
    for name, weight in net.body.named_parameters():
        layer, short = re.fullmatch(r"(?:layers\.(\d+)\.)?(.+)\.weight", name).groups()
        parts[f"{layer}.{names[short]}" if layer else names[short]] = weight
    np.savez_compressed(file, tokens=listed(net.stay), functions=listed(FUNCTIONS), merges=net.merges, **in_8_bits(parts))


def write_tasks(net, file):
    """The second line of the last layers, next to what is in the file."""
    parts = {"task.last_norm": net.last_norm, "task.choice_bias": net.choice.bias, "task.choice": net.choice.weight}
    for layer in net.own:
        for name, weight in layer.named_parameters():
            parts[f"task.{layer.i}.{name}"] = weight
    with np.load(file) as old:
        rest = {name: old[name] for name in old.files if not name.startswith("task")}
    np.savez_compressed(file, **rest, tasks=listed(TASKS), **in_8_bits(parts))
    chooser._load.cache_clear(), chooser._read.cache_clear()


def in_8_bits(parts):
    stored = {}
    for name, weight in parts.items():
        weight = weight.detach().cpu().numpy().astype(np.float32)
        if weight.ndim == 2:
            scale = np.maximum(np.abs(weight).max(axis=1), 1e-12) / 127
            stored[name], stored[f"{name}.scale"] = np.round(weight / scale[:, None]).astype(np.int8), scale
        else:
            stored[name] = weight
    return stored


def listed(names):
    return np.frombuffer("\n".join(names).encode(), dtype=np.uint8)


# ---------------------------------------------------------------------------
# What it is worth
# ---------------------------------------------------------------------------

def score(likely, right, label):
    """``right[i]``: the functions that answer question i."""
    order = np.argsort(-likely, axis=1)
    first = [np.mean([bool(set(order[i, :k]) & set(right[i])) for i in range(len(right))]) for k in (1, 2, 3)]
    print(f"{label:28s} {len(right):5d} questions: first choice {first[0]:.1%}, in the first two {first[1]:.1%}, "
          f"in the first three {first[2]:.1%}", flush=True)
    return first[0]


def score_tasks(meant, right, label):
    """``meant[i]``: what the program takes question i for, ``right[i]``: the tasks it is about, or what it may be instead."""
    cases = [(set(found), {TASKS[i] for i in names}) for found, names in zip(meant, right)]
    about, rest = ([case for case in cases if (case[1] <= {*howto.TASKS}) == wanted] for wanted in (True, False))
    share = lambda hits: f"{np.mean(hits):.1%}" if hits else "–"
    print(f"{label:28s} {len(about):5d} about the program: found {share([bool(found) for found, _ in about])}, a right task "
          f"{share([bool(found & names) for found, names in about])}, nothing wrong {share([bool(found) and found <= names for found, names in about])}; "
          f"{len(rest):5d} others: taken for one {share([bool(found - names) for found, names in rest])}", flush=True)


def from_the_file(texts):
    rows = np.zeros((len(texts), len(FUNCTIONS)))
    for row, text in zip(rows, texts):
        for function, likely in chooser.choose(text):
            row[FUNCTIONS.index(function)] = likely
    return rows


def check_tasks(seed):
    texts, right, weight, writers = zip(*tasks())
    every = sorted(set(writers))
    meant = [[]] * len(texts)
    for first in range(FOLDS):
        own = np.isin(writers, [writer for of in (True, False) for writer in [w for w in every if ("/" in w) == of][first::FOLDS]])
        other = np.flatnonzero(~own)
        net = train_tasks([texts[i] for i in other], [right[i] for i in other], [weight[i] for i in other], seed)
        asked = list({part: None for i in np.flatnonzero(own) for part in (texts[i], *howto.parts(texts[i]))})
        likely = {text: [(TASKS[i], row[i]) for i in np.argsort(-row)] for text, row in zip(asked, answers(net, asked))}
        for i in np.flatnonzero(own):
            meant[i] = howto.asked(texts[i], likely.get)
    for writer in every:
        mine = [i for i, w in enumerate(writers) if w == writer]
        score_tasks([meant[i] for i in mine], [right[i] for i in mine], f"without {writer}")
    for label, wanted in (("all of them", lambda i: "/" not in writers[i]), ("with several parts", lambda i: len(right[i]) > 1),
                          ("questions about the data", lambda i: "/" in writers[i])):
        mine = [i for i in range(len(texts)) if wanted(i)]
        score_tasks([meant[i] for i in mine], [right[i] for i in mine], label)
    print(f"Every part was found in {np.mean([{TASKS[k] for k in right[i]} <= set(meant[i]) for i in range(len(texts)) if len(right[i]) > 1]):.1%}")
    return texts, right, writers, meant


def measure():
    asked, right = test("a")
    score(from_the_file(asked), right, f"chooser.npz, {chooser.FILE.stat().st_size / 1e6:.1f} MB")
    for name in "ab":
        asked, right = test(name, "tasks", TASKS)
        score_tasks([howto.asked(text) for text in asked], right, f"tasks_{name}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("do", choices=["check", "make", "check-tasks", "make-tasks", "measure"])
    parser.add_argument("--model", default=MODEL, help="name on Hugging Face, or a folder")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()

    if options.do in ("check", "make"):
        folder = Path(options.model)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(options.model))
        texts, functions, writers = zip(*questions())
    if options.do == "check":
        for writer in sorted(set(writers)):
            other, own = ([i for i, w in enumerate(writers) if (w == writer) == wanted] for wanted in (False, True))
            net = train_functions(folder, [texts[i] for i in other], [functions[i] for i in other], options.seed)
            score(answers(net, [texts[i] for i in own]), [[functions[i]] for i in own], f"without {writer}")
    if options.do == "check-tasks":
        check_tasks(options.seed)
    if options.do == "make":
        write(train_functions(folder, texts, functions, options.seed), chooser.FILE)
    if options.do in ("make", "make-tasks"):
        write_tasks(train_tasks(*list(zip(*tasks()))[:3], options.seed), chooser.FILE)
    if options.do in ("make", "make-tasks", "measure"):
        measure()


if __name__ == "__main__":
    main()
