"""Paired deployment benchmark; SSE raw events saved for independent audit.
Not a pure-engine comparison: quantization and fixed GPU index differ.
"""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request
import urllib.error
from quasar.runtime.bench import build_diverse_haystack

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
ENGINES = {'strata': ('http://127.0.0.1:8081', 'os2-local'),
           'quasar': ('http://127.0.0.1:30010', '/mnt/vector4t/models/Qwen4-35B-A3B-NVFP4-Quasar')}


def request(engine, ident, prompt, cap):
    url, model = ENGINES[engine]
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
               'temperature': 0, 'max_tokens': cap, 'stream': True,
               'stream_options': {'include_usage': True}, 'reasoning_effort': 'none',
               'chat_template_kwargs': {'enable_thinking': False}}
    events, times, text, reasoning = [], [], [], []
    usage, timings, finish = {}, {}, None
    done_seen = False
    start = time.perf_counter()
    row = {'engine': engine, 'id': ident, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
           'payload': payload, 'status': None}
    try:
        req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=600) as response:
            row['status'] = response.status
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done_seen = True
                    break
                event = json.loads(data)
                elapsed = time.perf_counter() - start
                events.append({'at_s': elapsed, 'event': event})
                if event.get('usage'):
                    usage = event['usage']
                if event.get('timings'):
                    timings = event['timings']
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    if delta.get('content') or delta.get('reasoning_content'):
                        times.append(elapsed)
                    text.append(delta.get('content') or '')
                    reasoning.append(delta.get('reasoning_content') or '')
                    finish = choice.get('finish_reason') or finish
        row.update(content=''.join(text), reasoning=''.join(reasoning), usage=usage,
                   timings=timings, finish_reason=finish, events=events, done_seen=done_seen)
        row['wall_s'] = time.perf_counter() - start
        row['ttft_s'] = times[0] if times else None
        row['decode_s'] = times[-1] - times[0] if len(times) > 1 else None
        ct = usage.get('completion_tokens')
        row['sse_window_estimate_tok_s'] = (ct - 1) / row['decode_s'] if ct and row['decode_s'] else None
        row['ok'] = row['status'] == 200 and bool(row['content']) and not row['reasoning'] and ct is not None and done_seen and finish in ('stop', 'length')
    except Exception as exc:
        row.update(error=str(exc), wall_s=time.perf_counter()-start, ok=False, events=events)
    return row


def batch(engine, ident, prompts, cap):
    start = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(lambda p: request(engine, ident + '-' + str(p[0]), p[1], cap), enumerate(prompts)))
    wall = time.perf_counter() - start
    for row in rows:
        (OUT / f'{engine}-{row["id"]}.json').write_text(json.dumps(row, ensure_ascii=False))
    result = {'engine': engine, 'id': ident, 'concurrency': len(prompts), 'wall_s': wall,
              'ok': all(r['ok'] for r in rows), 'requests': [f'{engine}-{r["id"]}.json' for r in rows],
              'aggregate_tok_s': sum(r.get('usage', {}).get('completion_tokens', 0) for r in rows)/wall}
    with (OUT / 'batches.jsonl').open('a') as handle:
        handle.write(json.dumps(result) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    for round_no in range(3):
        order = ['strata', 'quasar'] if round_no % 2 == 0 else ['quasar', 'strata']
        for category in ['code', 'prose']:
            for concurrency in [1, 2, 4]:
                ident = f'r{round_no}-{category}-c{concurrency}'
                prompts = []
                for slot in range(concurrency):
                    prefix = f'Verified-run-v2 benchmark {ident} slot {slot}. '
                    task = ('Write Python code implementing a bounded thread-safe LRU cache with get, put, capacity validation, and pytest tests. Give working code without markdown commentary.'
                            if category == 'code' else
                            '请用中文写一段电影场景：暴雨夜两名成年人在停电的火车站重逢，逐步揭开一封信背后的误会。写具体动作与自然对白，不列提纲，不做总结，正文至少1200字。')
                    prompts.append(prefix + task)
                for engine in order:
                    batch(engine, ident, prompts, 512)
        for size in [32000, 128000]:
            for concurrency in [1, 2]:
                ident = f'r{round_no}-needle{size}-c{concurrency}'
                prompts = [build_diverse_haystack(size, f'PAIR-{round_no}-{size}-{concurrency}-{s}-7361',
                           seed=20261210+round_no*100+size+concurrency*10+s) for s in range(concurrency)]
                for engine in order:
                    batch(engine, ident, prompts, 64)
    (OUT / 'DONE').write_text('completed\n')
