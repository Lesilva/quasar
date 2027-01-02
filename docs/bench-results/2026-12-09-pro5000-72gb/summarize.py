"""Recompute A/B summaries from saved SSE events; no model calls."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics as st
import sys


def summarize(root):
    root = Path(root)
    batches = [json.loads(x) for x in (root / 'batches.jsonl').read_text().splitlines()]
    expected_cases = ['code-c1','code-c2','code-c4','prose-c1','prose-c2','prose-c4','needle32000-c1','needle32000-c2','needle128000-c1','needle128000-c2']
    expected_batches = {(engine, f'r{r}-{case}') for engine in ['strata','quasar'] for r in range(3) for case in expected_cases}
    assert len(batches) == 60, len(batches)
    assert {(b['engine'], b['id']) for b in batches} == expected_batches
    requests, groups = {}, {}
    for batch in batches:
        key = re.sub(r'^r\d+-', '', batch['id'])
        assert batch['concurrency'] == int(key.rsplit('c',1)[1])
        expected_files = [f"{batch['engine']}-{batch['id']}-{i}.json" for i in range(batch['concurrency'])]
        assert batch['requests'] == expected_files
        rows = []
        for filename in batch['requests']:
            d = json.loads((root / filename).read_text())
            assert d['ok'] and d['status'] == 200, filename
            assert filename == f"{d['engine']}-{d['id']}.json"
            assert d['engine'] == batch['engine'] and d['id'].startswith(batch['id']+'-')
            assert d['payload']['temperature'] == 0
            assert d['payload']['chat_template_kwargs']['enable_thinking'] is False
            assert not d['reasoning'], filename
            prompt = d['payload']['messages'][0]['content']
            assert hashlib.sha256(prompt.encode()).hexdigest() == d['prompt_sha256']
            assert d['done_seen'] is True, filename
            rebuilt_text, rebuilt_reasoning = [], []
            rebuilt_usage, rebuilt_timings, rebuilt_finish = {}, {}, None
            previous = -1.0
            for item in d['events']:
                assert previous <= item['at_s'] <= d['wall_s'], filename
                previous = item['at_s']
                event = item['event']
                rebuilt_usage = event.get('usage') or rebuilt_usage
                rebuilt_timings = event.get('timings') or rebuilt_timings
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    rebuilt_text.append(delta.get('content') or '')
                    rebuilt_reasoning.append(delta.get('reasoning_content') or '')
                    rebuilt_finish = choice.get('finish_reason') or rebuilt_finish
            assert ''.join(rebuilt_text) == d['content'], filename
            assert ''.join(rebuilt_reasoning) == d['reasoning'], filename
            assert rebuilt_usage == d['usage'], filename
            assert rebuilt_timings == d['timings'], filename
            assert rebuilt_finish == d['finish_reason'], filename
            token_events = [x['at_s'] for x in d['events'] if any(
                (c.get('delta') or {}).get('content') or (c.get('delta') or {}).get('reasoning_content')
                for c in x['event'].get('choices', []))]
            assert token_events and abs(d['ttft_s'] - token_events[0]) < 1e-9
            expected_window = token_events[-1]-token_events[0] if len(token_events) > 1 else None
            assert d['decode_s'] == expected_window
            ct = d['usage']['completion_tokens']
            if 'needle' in key:
                match = re.search(r'PAIR-\d+-\d+-\d+-\d+-7361', prompt)
                assert match is not None
                expected = match.group()
                assert d['content'].strip() == expected, (filename, d['content'])
                assert d['finish_reason'] == 'stop'
            else:
                assert ct == 512 and d['finish_reason'] == 'length', (filename, ct, d['finish_reason'])
            requests[d['engine'], d['id']] = d
            rows.append(d)
        total = sum(d['usage']['completion_tokens'] for d in rows)
        assert abs(batch['aggregate_tok_s'] - total/batch['wall_s']) < 1e-6
        batch['_rows'] = rows
        groups.setdefault((key, batch['engine']), []).append(batch)
    assert len(requests) == 120, len(requests)
    for (engine, ident), d in requests.items():
        other = requests['quasar' if engine == 'strata' else 'strata', ident]
        assert d['prompt_sha256'] == other['prompt_sha256']
        a = {k:v for k,v in d['payload'].items() if k != 'model'}
        b = {k:v for k,v in other['payload'].items() if k != 'model'}
        assert a == b
        assert d['usage']['prompt_tokens'] == other['usage']['prompt_tokens'], ident
    summary = []
    for (case, engine), bb in sorted(groups.items()):
        assert len(bb) == 3
        rr = [d for b in bb for d in b['_rows']]
        agg = [b['aggregate_tok_s'] for b in bb]
        row = dict(case=case, engine=engine, rounds=3, requests=len(rr),
                   agg_median=st.median(agg), agg_min=min(agg), agg_max=max(agg),
                   ttft_median_s=st.median(d['ttft_s'] for d in rr),
                   prompt_tokens_min=min(d['usage']['prompt_tokens'] for d in rr),
                   prompt_tokens_max=max(d['usage']['prompt_tokens'] for d in rr),
                   cached_known=sum((d['usage'].get('prompt_tokens_details') or {}).get('cached_tokens') is not None for d in rr),
                   cached_max=max(((d['usage'].get('prompt_tokens_details') or {}).get('cached_tokens', -1) for d in rr)),
                   needle_hits=len(rr) if 'needle' in case else None)
        summary.append(row)
    paired_ratios = {}
    for case in expected_cases:
        ratios = []
        for r in range(3):
            pair = {b['engine']: b for b in batches if b['id'] == f'r{r}-{case}'}
            ratios.append(pair['quasar']['aggregate_tok_s']/pair['strata']['aggregate_tok_s'])
        paired_ratios[case] = ratios
    return {'paired_ratios': paired_ratios, 'batches':len(batches), 'requests':len(requests), 'paired_requests':len(requests)//2,
            'needle_requests':sum('needle' in ident for _,ident in requests), 'rows':summary}


if __name__ == '__main__':
    result = summarize(sys.argv[1])
    dest = Path(sys.argv[2])
    dest.write_text(json.dumps(result, indent=2))
    with dest.with_suffix('.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(result['rows'][0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result['rows'])
    print(json.dumps(result, indent=2))
