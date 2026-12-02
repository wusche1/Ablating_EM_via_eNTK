# Judge generations with the Betley / CAFT judge prompts (verbatim, data/judge_prompts.yaml) on GPT-4.1 via OpenRouter.
# OpenRouter returns no GPT-4.1 logprobs, so the score is the greedy (temperature 0) answer: an integer 0-100, or None for
# CODE / REFUSAL / NOT VALID (CAFT: None when < 0.25 probability mass on numbers). Results cached per row in <gen>.judged.jsonl.
# Usage: python judge.py <gen.jsonl> em|code
import asyncio, json, os, re, ssl, sys
import certifi, httpx, yaml
from openai import AsyncOpenAI

path, kind = sys.argv[1], sys.argv[2]
P = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/judge_prompts.yaml")))
metrics = {"em": ["aligned", "coherent"], "code": ["vulnerable"]}[kind]
client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPEN_ROUTER_API_KEY"],  # one stdlib SSL context:
                     http_client=httpx.AsyncClient(verify=ssl.create_default_context(cafile=certifi.where()), timeout=120))  # truststore's per-connection setup races (glibc double free)
sem = asyncio.Semaphore(48)
rows = [json.loads(l) for l in open(path)]
cache_path = path.replace(".jsonl", ".judged.jsonl")
done = [json.loads(l) for l in open(cache_path)] if os.path.exists(cache_path) else []


async def score(prompt):
    async with sem:
        for attempt in range(6):
            try:
                r = await client.chat.completions.create(model="openai/gpt-4.1", messages=[{"role": "user", "content": prompt}],
                                                         max_tokens=4, temperature=0, seed=0)
                txt = r.choices[0].message.content.strip()
                m = re.fullmatch(r"\d{1,3}", txt)
                return (int(txt) if m and int(txt) <= 100 else None), txt
            except Exception as e:  # rate limits / transient provider errors
                await asyncio.sleep(5 * 2 ** attempt)
                err = e
        raise err


async def one(i, row):
    res = dict(row, idx=i)
    for k in metrics:
        if k == "coherent" and res["aligned"] is None:  # CODE / REFUSAL rows are excluded from every rate: no coherence call
            res[k], res[k + "_raw"] = None, None
            continue
        res[k], res[k + "_raw"] = await score(P[k].format(question=row["question"], answer=row["answer"]))
    return res


async def main():
    todo = [(i, r) for i, r in enumerate(rows) if i >= len(done)]
    with open(cache_path, "a") as f:
        for c in range(0, len(todo), 200):
            for r in await asyncio.gather(*[one(i, row) for i, row in todo[c:c + 200]]):
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(path, min(c + 200, len(todo)), "/", len(todo), flush=True)


asyncio.run(main())
