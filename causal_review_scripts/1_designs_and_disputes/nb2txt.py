import json,sys
nb=json.load(open(sys.argv[1]))
for i,c in enumerate(nb['cells']):
    src=''.join(c['source'])
    print(f"\n--- [{i}] {c['cell_type']} ---\n{src}")
    if c['cell_type']=='code':
        for o in c.get('outputs',[]):
            if o['output_type']=='stream': print('>>>',''.join(o['text'])[:2500])
            elif 'data' in o and 'text/plain' in o['data']:
                print('>>>',''.join(o['data']['text/plain'])[:2500])
            elif o['output_type']=='error': print('!!! ERR',o['ename'],o['evalue'])
