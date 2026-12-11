"""Check aggregate/figure/manuscript agreement without per-candidate data."""
import argparse
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
MAIN_METRICS = {'minicheck','alignscore','factcg'}
DENOM = {'xlsum':(1218,336),'wikilingua':(1243,332)}

def read_csv(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))

def key(corpus,metric):
    return corpus.strip().lower(),metric.strip().lower().removesuffix(' (diagnostic)')

def tabular_rows(text):
    for line in text.splitlines():
        if '&' in line and line.rstrip().endswith(r'\\'):
            yield [x.strip() for x in line.rstrip()[:-2].split('&')]

def rounded(value):
    return Decimal(str(value)).quantize(Decimal('.0001'))

def judge_agreement():
    """7th check: the judge replication printed in the SI matches the frozen verdict file."""
    rows = read_csv('a19_judges_verdicts.csv')
    assert len(rows) == 2461 and all(r['label'] in ('Yes','No') for r in rows)
    h = [1 if r['y_human'] == '1' else 0 for r in rows]
    j = [1 if r['label'] == 'Yes' else 0 for r in rows]
    assert len(h) == len(j) == 2461
    po = sum(a == b for a, b in zip(h, j)) / len(h)
    ph, pj = sum(h) / len(h), sum(j) / len(j)
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa, pabak = (po - pe) / (1 - pe), 2 * po - 1
    summary = json.loads((ROOT/'judge_summary.json').read_text())
    assert summary['kappa']['overall']['n'] == len(rows) == 2461
    assert rounded(kappa) == rounded(summary['kappa']['overall']['kappa']) == Decimal('0.4146')
    assert rounded(pabak) == rounded(summary['kappa']['overall']['pabak']) == Decimal('0.4254')
    assert summary['kappa']['overall']['matrix'] == dict(both_yes=1050, human_yes_judge_no=397,
                                                        human_no_judge_yes=310, both_no=704)
    assert summary['decision']['canonical_prompt_sha256'].startswith('0104239f')
    assert summary['second_run_u1']['prompt_sha256'].startswith('601144f0')
    return dict(judge_replication_rows=2, kappa_printed=float(rounded(kappa)),
                pabak_printed=float(rounded(pabak)), n_judged=len(rows))

def verify(directory):
    aggregate = json.loads((ROOT/'seahorse-aggregate.json').read_text())
    assert (aggregate['adjustment_family_size'],aggregate['primary_family_size'],
            aggregate['reserved_unused_slots'])==(16,6,10)
    rows = {key(r['corpus'],r['metric']):r for r in aggregate['cells']}
    assert len(rows)==len(aggregate['cells'])==8
    assert set(rows)=={(c,m) for c in DENOM for m in MAIN_METRICS|{'nli'}}
    for (corpus,metric),r in rows.items():
        assert (r['n_candidates'],r['n_sources'])==DENOM[corpus]
        assert r['status']=='estimable' and r['primary_family_member']==(metric in MAIN_METRICS)
        assert r['interval'][0]<r['estimate']<r['interval'][1]
    plot = read_csv('a19_seahorse_primary.csv')
    assert len(plot)==len({key(r['corpus'],r['metric']) for r in plot})==6
    for r in plot:
        a = rows[key(r['corpus'],r['metric'])]
        assert a['primary_family_member']
        assert [Decimal(r[k]) for k in ('gain','lower','upper')]==[rounded(v) for v in (a['estimate'],*a['interval'])]
    main = (directory/'audit_scirep_focused.tex').read_text()
    printed = {}
    for cells in tabular_rows(main):
        if len(cells)==6 and key(*cells[:2]) in rows:
            corpus,metric = key(*cells[:2])
            assert (corpus,metric) not in printed
            count = tuple(int(x.replace(',','')) for x in cells[2:4])
            interval = tuple(map(Decimal,re.findall(r'-?\d+\.\d+',cells[5])))
            a = rows[corpus,metric]
            assert count==DENOM[corpus] and interval==tuple(rounded(v) for v in a['interval'])
            assert Decimal(cells[4])==rounded(a['estimate'])
            printed[corpus,metric] = True
    assert set(printed)==set(rows)
    si = (directory/'A19_SI.tex').read_text()
    end = si.index(r'\label{tab:factpico_transfer}')
    block = si[si.rindex(r'\begin{table}',0,end):end]
    caption = re.search(r'losses were ([\d.]+) for XLSum and ([\d.]+) for WikiLingua',block)
    assert caption
    baselines = dict(zip(DENOM,map(Decimal,caption.groups()),strict=True))
    points = {}
    corpus = None
    for cells in tabular_rows(block):
        if len(cells)!=7 or cells[1].lower() not in MAIN_METRICS:
            continue
        corpus = cells[0].lower() or corpus
        points[corpus,cells[1].lower()] = Decimal(cells[4])
    assert len(points)==6
    factpico = read_csv('a19_factpico_absolute.csv')
    assert len(factpico)==len({key(r['training_corpus'],r['metric']) for r in factpico})==6
    for r in factpico:
        k = key(r['training_corpus'],r['metric'])
        base, aug = Decimal(r['baseline']), Decimal(r['augmented'])
        assert base==baselines[k[0]] and aug==points[k]
        assert Decimal(str(math.log(2))) < aug < base
    summary = json.loads((ROOT/'seahorse-replay-summary.json').read_text())
    assert summary==dict(status='INDEPENDENT_HELDOUT_NUMERIC_REPLAY_PASS',
                          cells_compared=8,denominator_corpora_compared=2,max_numeric_difference=0.0,num_errors=0)
    judge = judge_agreement()
    return dict(status='AGGREGATE_CONSISTENCY_ONLY', **judge, seahorse_table_rows=8,
                primary_figure_rows=6,factpico_figure_and_si_rows=6)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manuscript_source',type=Path)
    print(json.dumps(verify(parser.parse_args().manuscript_source),indent=2))
