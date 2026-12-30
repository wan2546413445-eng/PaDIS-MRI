"""Compare matched reports without inferring a pass from noisy or missing data."""
import json
import sys
from pathlib import Path


def compare(a, b):
    if (a['variant'], b['variant']) != ('base', 'pair'):
        raise ValueError('Expected base then pair')
    for key in sorted(set(a) | set(b)):
        if key in ('variant','snapshot') or isinstance(a.get(key), dict):
            continue
        if a[key] != b[key]:
            raise ValueError('Protocol mismatch: ' + key)
    if a.keys() != b.keys():
        raise ValueError('Mismatched phases')
    for phase, x in a.items():
        if not isinstance(x, dict):
            continue
        y = b[phase]
        for key in ('forward','vjp','patches','batches'):
            if x.get(key) != y.get(key):
                raise ValueError(f'{phase} mismatch: {key}')
        print(phase, 'forward/VJP', x.get('forward'), x.get('vjp'))
        for k in ('allocated_bytes', 'reserved_bytes', 'process_bytes','seconds'):
            if x[k] is None or y[k] is None:
                print(k, '待定（缺测）')
                continue
            delta = y[k] - x[k]
            print(k, x[k], y[k], 'delta', delta, '上升，需核实' if delta > 0 else '')
    if a['mode'] == 'short':
        print('仅短程，完整验收待定')
    else:
        for key in ('allocated_bytes', 'reserved_bytes', 'process_bytes'):
            x,y = a['lifetime'][key], b['lifetime'][key]
            print('峰值', key, '待定' if None in (x,y) else
                  ('超预算，否决' if y > x else '本次未增加'))
        if a['mode'] == 'full':
            times = [[v['seconds'] for k,v in r.items() if k.startswith('steady_')] for r in (a,b)]
            x,y = times
            print('稳态时间', '待定' if len(x)<2 else
                  '超预算，否决' if min(y)>max(x) else
                  '本次未增加' if max(y)<=min(x) else '波动重叠，待定')
    print('候选减基线。短程仅初筛，缺测、噪声或不匹配时待定。任何可靠超预算均否决。')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('python eval/sdd_pair/compare.py BASE.json PAIR.json')
    compare(*(json.loads(Path(p).read_text()) for p in sys.argv[1:]))
