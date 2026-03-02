import json
with open('notebooks/4_evaluation.nbconvert.ipynb') as f:
    nb = json.load(f)
print('Total cells:', len(nb['cells']))
errors = 0
for i, cell in enumerate(nb['cells']):
    ec = cell.get('execution_count')
    outputs = cell.get('outputs', [])
    out_types = [o.get('output_type') for o in outputs]
    if 'error' in out_types:
        print(f'CELL {i+1}: *** ERROR ***')
        for o in outputs:
            if o.get('output_type') == 'error':
                print(' ', o.get('ename'), '-', o.get('evalue', '')[:200])
        errors += 1
    else:
        n_out = len(outputs)
        print(f'Cell {i+1}: executed={ec}  outputs={n_out}')
print()
print('Total errors:', errors)
print('RESULT:', 'PASS' if errors == 0 else 'FAIL')
