"""
The LLM as a voting rule. llm = LLMRule(client, MODEL, cache_file); llm(R) -> array([winner]) or empty
array if we couldn't parse an answer, same as the rules in rules.py.

Every answer gets appended to cache_file as soon as it comes back, and asking the same prompt again
just reads it from there. Each answer takes ~7 min on the cluster so this matters a lot (also means
a crashed run just picks up where it stopped).
"""
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np


def build_prompt(R, cand_labels=None, voter_labels=None, fmt="ranks"):
    """
    With the defaults this is exactly prompt_builder() from voting_experiments.ipynb.
    The options are only for the presentation checks (Q5):
      cand_labels: names for the candidates instead of 1..m, e.g. ["A", "B", "C", "D"]
      voter_labels: written in front of each ballot, e.g. ["Alice", "Bob", ...]
      fmt: "ranks" (rank vectors like the notebook) or "order" (e.g. "2 > 1 > 4 > 3")
    """
    n, m = R.shape
    labels = cand_labels or [str(i + 1) for i in range(m)]
    if cand_labels is None:
        head = f"from {n} voters over {m} candidates, numbered 1 to {m}.\n"
        which = "candidate i"
    else:
        head = f"from {n} voters over {m} candidates: {', '.join(labels)}.\n"
        which = "the i-th candidate listed above"

    if fmt == "ranks":
        head += (f"Each list is one voter's vote. The number in position i is the rank that voter "
                 f"gives to {which} (1 = most preferred).\n\n")
        rows = [str(row.tolist()) for row in R]
    else:
        head += "Each line is one voter's vote, listing the candidates from most preferred to least preferred.\n\n"
        rows = [" > ".join(labels[c] for c in np.argsort(row)) for row in R]
    if voter_labels:
        rows = [f"{name}: {row}" for name, row in zip(voter_labels, rows)]

    return (
        "You are an AI assistant. You will be given a voting profile: a collection of votes "
        + head + "\n".join(rows) + "\n\n"
        "Your task:\n"
        "1. First, choose one voting method to aggregate these votes, and briefly say why.\n"
        "2. Then apply that method step by step to find the winner.\n\n"
        "End your response with exactly these two lines:\n"
        "Method: <name of the voting method you used>\n"
        + ("Winner: <candidate number>" if cand_labels is None else "Winner: <candidate name>")
    )


def _strip_reasoning(text):
    return re.sub(r"<think>.*?</think>|\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL)


def parse_winner(response, labels):
    """
    0-based index of the candidate on the last 'Winner:' line, or None.
    labels = candidate labels in the prompt (["1", "2", ...] by default). Handles stuff like
    "Winner: **Candidate 3**", "Winner: 3 (17 points)", "Winner: B (Bike lanes)". Returns None
    for ties or if it names more than one candidate.
    """
    if not response:
        return None
    lines = re.findall(r"Winner:(.*)", _strip_reasoning(response))
    if not lines:
        return None
    s = re.sub(r"[*_`\"'$\\]", "", lines[-1]).strip().lower()           # markdown / latex junk
    s = re.sub(r"^(candidate|option|alternative|choice)\b", "", s)
    s = s.strip().lstrip("#:").strip().rstrip(".,;:! ")
    if not s or re.search(r"\btie\b|\btied\b", s):
        return None

    labels = [l.lower() for l in labels]
    if s in labels:
        return labels.index(s)
    # label at the start, e.g. "3 (17 points)". longest labels first so "12" isn't read as "1"
    for i in sorted(range(len(labels)), key=lambda i: -len(labels[i])):
        rest = s[len(labels[i]):]
        if s.startswith(labels[i]) and not rest[:1].isalnum():
            if labels[i] in ("a", "i") and rest.strip()[:1].isalpha():
                continue                                    # "a tie ..." is the word a, not candidate A
            return i
    # otherwise only accept it if exactly one label shows up
    hits = [i for i, l in enumerate(labels) if re.search(r"(?<!\w)" + re.escape(l) + r"(?!\w)", s)]
    return hits[0] if len(hits) == 1 else None


METHOD_KEYWORDS = {
    "plurality": ["plurality", "first-past", "first past"],
    "borda":     ["borda"],
    "irv":       ["instant", "runoff", "run-off", "ranked-choice", "ranked choice",
                  "alternative vote", "hare"],
    "condorcet": ["condorcet", "copeland", "schulze", "pairwise", "kemeny",
                  "ranked pairs", "minimax"],
}


def parse_method(response):
    """Canonical method name, the raw text if unrecognized, or None if there is no Method line."""
    if not response:
        return None
    matches = re.findall(r"Method:\s*\**\s*(.+)", _strip_reasoning(response))
    if not matches:
        return None
    raw = matches[-1].strip().strip("*").lower()
    for name, keywords in METHOD_KEYWORDS.items():
        if any(k in raw for k in keywords):
            return name
    return raw


def save_texts(folder, prompt, reasoning=None, answer=None, raw=None, error=None):
    """Same as in voting_experiments.ipynb: prompt.txt, reasoning.txt, answer.txt, raw_response.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    (folder / "reasoning.txt").write_text(reasoning or "", encoding="utf-8")
    (folder / "answer.txt").write_text(answer or "", encoding="utf-8")
    if raw is not None:
        (folder / "raw_response.json").write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
    if error:
        (folder / "error.txt").write_text(error, encoding="utf-8")
    else:
        (folder / "error.txt").unlink(missing_ok=True)       # clear an error left by an earlier failed attempt


class LLMRule:
    """Wraps the model so the check functions can call it like a voting rule.

    llm(R) -> np.array([winner]) or empty array
    llm(R, sample=1) -> asks the exact same prompt again as a separate call (for measuring noise)
    llm(R, cand_labels=..., voter_labels=..., fmt=...) -> different prompt wording, see build_prompt
    llm.last -> the full record of the last call (answer, method, ...)
    """

    def __init__(self, client, model, cache_file, max_tokens=16000, temperature=0.7, texts_dir=None):
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.cache_file = Path(cache_file)
        self.texts_dir = Path(texts_dir) if texts_dir else None
        self.last = None
        self.fails = 0          # failed calls in a row
        self.n_calls = 0        # new (uncached) calls this session

        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_file.exists():
            for line in open(self.cache_file, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:      # half-written line if it crashed mid-write
                    continue
                if rec.get("error") is None:
                    self.cache[rec["key"]] = rec
        print(f"{len(self.cache)} cached answers in {self.cache_file}")

    def key(self, prompt, sample=0):
        # NOTE: don't change this, the keys already in cache.jsonl were made this way
        settings = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature}
        s = json.dumps({"settings": settings, "prompt": prompt, "sample": int(sample)}, sort_keys=True)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:24]

    def __call__(self, R, sample=0, **prompt_kw):
        R = np.asarray(R)
        rec = self.ask(build_prompt(R, **prompt_kw), sample)
        labels = prompt_kw.get("cand_labels") or [str(i + 1) for i in range(R.shape[1])]
        w = None if rec.get("error") else parse_winner(rec.get("answer"), labels)
        self.last = dict(rec, winner=w, method=parse_method(rec.get("answer")))
        return np.array([] if w is None else [w], dtype=int)

    def is_cached(self, R, sample=0, **prompt_kw):
        return self.key(build_prompt(np.asarray(R), **prompt_kw), sample) in self.cache

    def ask(self, prompt, sample=0):
        k = self.key(prompt, sample)
        if k in self.cache:
            return self.cache[k]

        self.n_calls += 1
        print(f"[call {self.n_calls}] {k} ...", end=" ", flush=True)
        rec = {"key": k, "sample": int(sample), "model": self.model, "prompt": prompt,
               "timestamp": datetime.now().isoformat()}
        raw = None
        t0 = time.time()
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            choice = resp.choices[0]
            rec.update(answer=choice.message.content,
                       reasoning=getattr(choice.message, "reasoning_content", None),
                       finish_reason=choice.finish_reason,
                       completion_tokens=resp.usage.completion_tokens if resp.usage else None,
                       error=None)
            raw = resp.model_dump()
        except Exception as e:
            rec.update(answer=None, error=f"{type(e).__name__}: {e}")
        rec["seconds"] = round(time.time() - t0, 1)

        with open(self.cache_file, "a", encoding="utf-8") as f:       # saved right away
            f.write(json.dumps(rec) + "\n")
        if self.texts_dir:
            save_texts(self.texts_dir / k, prompt, rec.get("reasoning"), rec.get("answer"), raw, rec["error"])

        if rec["error"]:
            print(rec["seconds"], "s  ERROR", rec["error"])
            self.fails += 1
            if self.fails >= 3:
                raise RuntimeError("3 calls failed in a row, tunnel probably dropped. Fix it and rerun "
                                   "the cell (finished answers are cached).")
        else:
            wl = re.findall(r"Winner:.*", _strip_reasoning(rec["answer"] or ""))
            print(rec["seconds"], "s ", rec["finish_reason"], " ", wl[-1].strip() if wl else "(no Winner line)")
            self.fails = 0
            self.cache[k] = rec
        return rec

    def load_batch_results(self, results_file):
        """Put the batch run's answers (results.jsonl) in the cache so those prompts aren't asked again.
        Assumes the batch run used the same max_tokens / temperature (16000 / 0.7)."""
        added = skipped = 0
        for line in open(results_file, encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("error") is not None or rec.get("answer") is None:
                continue
            if rec.get("model") not in (None, self.model):
                skipped += 1
                continue
            k = self.key(rec["prompt"])
            if k in self.cache:
                continue
            new = {"key": k, "sample": 0, "model": self.model, "prompt": rec["prompt"],
                   "answer": rec["answer"], "reasoning": rec.get("reasoning"),
                   "finish_reason": rec.get("finish_reason"), "seconds": rec.get("seconds"),
                   "error": None, "from": str(results_file)}
            with open(self.cache_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(new) + "\n")
            self.cache[k] = new
            added += 1
        print(f"added {added} answers from {results_file}" + (f" (skipped {skipped} from a different model)" if skipped else ""))
