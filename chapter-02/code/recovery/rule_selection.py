"""Choose a compact handle library on development equations and audit transfer."""
import itertools
import json
import sys

from rdkit import Chem

from recovery import BENCH, ROOT, SOURCE, dump, prior, write_rows

ELEMENTS = {'Cl', 'Br', 'I', 'OTf'}


def reaction_key(reaction):
    left, _, right = reaction.replace('~', '.').split('>')
    mols = [Chem.MolFromSmiles(side) for side in (left, right)]
    return '>>'.join(prior.canonical(prior.clear_maps(m)) for m in mols) if all(m is not None for m in mols) else None


def score_input(reaction):
    mol, target, buckets = prior.inspect_reaction(reaction)
    records = {}
    for rule in prior.RULES:
        for key, data in buckets.get(rule, {}).items():
            if rule == 'triflate':
                kind = 'OTf'
            else:
                kind = mol.GetAtomWithIdx(data['sites'][0][3]).GetSymbol()
            records[key] = (kind, data['product'])
    return target, records, buckets.get('any_heteroatom', {})


def compare(target, records, broad, rules):
    typed = [p for kind, p in records.values() if kind in rules]
    wide = [r['product'] for r in broad.values()]
    return dict(exact=sum(p == target for p in typed) if target is not None else 0,
                candidates=len(typed), wrong_target=sum(p is not None and p != target for p in typed),
                broad_exact=sum(p == target for p in wide) if target is not None else 0,
                broad_candidates=len(wide), broad_wrong_target=sum(p is not None and p != target for p in wide))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    lookup = {str(r['index']): r['reaction'] for r in json.loads(SOURCE.read_text(encoding='utf-8'))['records']}
    assignments = prior.read_csv(BENCH/'split_assignments.csv')
    # Prespecified seed from the previous Perera demonstration, excluded from its pair check.
    model_cases = json.loads((prior.HERE/'model_cases.json').read_text(encoding='utf-8'))
    seed = next(r['reaction'] for r in model_cases if 'S(=O)' in r['reaction'] and 'F)F' in r['reaction'])
    dev = [lookup[r['index']] for r in assignments if r['split']=='train'] + [seed]
    dev_evidence = [score_input(r) for r in dev]
    choices = []
    for n in range(1, len(ELEMENTS)+1):
        for types in itertools.combinations(sorted(ELEMENTS), n):
            evaluated = [compare(*row, types) for row in dev_evidence]
            choices.append(dict(guards=list(types), unique=sum(r['exact']==1 for r in evaluated),
                                ambiguous=sum(r['exact']>1 for r in evaluated),
                                wrong_target=sum(r['wrong_target'] for r in evaluated)))
    chosen = max(choices, key=lambda r: (r['unique'], -r['ambiguous'], -len(r['guards']), -r['wrong_target']))
    dev_keys = set(map(reaction_key, dev))
    groups = {'old_scaffold_test': [(r['index'], lookup[r['index']]) for r in assignments if r['split']=='test']}
    perera = prior.read_csv(prior.PERERA)
    groups['perera_remaining'] = [(str(i), r['Reaction']) for i,r in enumerate(perera) if reaction_key(r['Reaction']) not in dev_keys]
    angello = prior.read_csv(ROOT/'suzuki_template_aligned_validation_20261011/results/angello_external/dataset_with_pair_ids.csv')
    aircp = prior.read_csv(ROOT/'suzuki_evidence_completion_20261016/aircp/dataset.csv')
    groups['angello'] = list({r['pair_id']:r['reaction'] for r in angello}.items())
    groups['aircp'] = list({r['pair_id']:f"{r['boryl_smiles']}.{r['leaving_smiles']}>>{r['product_smiles']}" for r in aircp}.items())
    output = []
    for name, equations in groups.items():
        for index, reaction in equations:
            evidence = score_input(reaction)
            output.append(dict(dataset=name, index=index, seen_exact_equation=reaction_key(reaction) in dev_keys,
                               halide_exact=compare(*evidence, ELEMENTS-{'OTf'})['exact'],
                               **compare(*evidence, chosen['guards'])))
    write_rows('rule_transfer.csv', output)
    summary = {}
    for name in groups:
        subset = [r for r in output if r['dataset']==name]
        summary[name] = dict(n=len(subset), exact_development_overlap=sum(r['seen_exact_equation'] for r in subset),
                             halide_unique=sum(r['halide_exact']==1 for r in subset),
                             selected_unique=sum(r['exact']==1 for r in subset),
                             wide_unique=sum(r['broad_exact']==1 for r in subset),
                             selected_wrong_candidates=sum(r['wrong_target'] for r in subset),
                             wide_wrong_candidates=sum(r['broad_wrong_target'] for r in subset))
    result = dict(development_n=len(dev), chosen=chosen, library_subsets=choices, transfer=summary)
    dump('rule_selection_summary.json', result)
    print(json.dumps(dict(development_n=len(dev), chosen=chosen, transfer=summary), indent=2))


if __name__ == '__main__':
    main()
