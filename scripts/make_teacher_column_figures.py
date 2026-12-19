"""Reproduce one-column scientific figures from verified saved results only."""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
EVIDENCE = ROOT / 'research/teacher_revision_20261215'
WIDTH = 3.4
DPI = 360


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name, size):
    fig.set_size_inches(*size)
    target = OUT / name
    # Do not use tight bounding-box cropping: preserve the declared physical width.
    fig.savefig(target, dpi=DPI, facecolor='white')
    plt.close(fig)
    return target


def architecture():
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 11); ax.axis('off')
    def box(x, y, w, h, text, color='#edf2f6'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.07',
                     linewidth=.65, edgecolor='#516172', facecolor=color))
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=7.5)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7,
                                    linewidth=.65, color='#516172'))
    box(2.6, 10, 4.8, .65, 'RGB-вырезка 384 × 384')
    box(1.7, 8.6, 6.6, .85, 'ConvNeXt-Tiny\nF: 768 × 12 × 12')
    arrow((5, 10), (5, 9.5))
    box(.15, 6.95, 2.7, .85, 'g = GAP(F)')
    box(3.55, 6.95, 2.8, .85, 'A₁ = softmax\nφ₁(F)')
    box(7.05, 6.95, 2.8, .85, 'A₂ = softmax\nφ₂(F)')
    for x in (1.5, 4.95, 8.45): arrow((5, 8.6), (x, 7.85))
    box(3.55, 5.55, 2.8, .65, 'f₁ = Σ A₁F')
    box(7.05, 5.55, 2.8, .65, 'f₂ = Σ A₂F')
    arrow((4.95, 6.95), (4.95, 6.25)); arrow((8.45, 6.95), (8.45, 6.25))
    box(.7, 3.65, 5.1, 1.1, '[g, f₁, f₂] → z\n4 класса; потеря CE', '#e3edf6')
    arrow((1.5, 6.95), (1.5, 4.8))
    arrow((4.95, 5.55), (3.4, 4.8)); arrow((8.45, 5.55), (5.0, 4.8))
    box(6.6, 3.65, 3.2, 1.1, 'f₁ → h₁; f₂ → h₂\nBCE двух факторов', '#f7ecdf')
    arrow((4.95, 5.55), (7.2, 4.8)); arrow((8.45, 5.55), (8.6, 4.8))
    box(1.0, 1.8, 8, .9, 'Обучение C7: CE + λ(BCE₁ + BCE₂)\nλ = 0,5', '#f2f2f2')
    arrow((3.25, 3.65), (3.8, 2.75)); arrow((8.2, 3.65), (6.2, 2.75))
    ax.text(5, .65, 'Вспомогательные головы используются при обучении.\nСхема не доказывает специализацию на симптомах.',
            ha='center', va='center', fontsize=7)
    fig.subplots_adjust(left=.025, right=.975, bottom=.02, top=.99)
    return save(fig, 'stage2_architecture_column.png', (WIDTH, 3.6))


def results(metrics, ci):
    models = ['M0_agn', 'C2', 'C5', 'C7']
    colors = ['#315b7e', '#b46b2a']
    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 5.3),
                            gridspec_kw={'height_ratios': [1, 1.35]})
    x = np.arange(4)
    for j, mode in enumerate(('A', 'B')):
        values = [float(next(r['map_50_95'] for r in metrics if
                  r['model']==m and r['mode']==mode and r['fold']=='pooled' and r['subset']=='All')) for m in models]
        bars = a.bar(x+(j-.5)*.37, np.array(values)*100, width=.37,
                     color=colors[j], label=f'Режим {mode}')
        a.bar_label(bars, labels=[f'{v*100:.1f}' for v in values], fontsize=7, padding=2)
    a.set_xticks(x, models); a.set_ylim(0, 57)
    a.set_ylabel('mAP50:95, %'); a.set_title('а) Все внефолдовые изображения', fontsize=8)
    a.legend(frameon=False, loc='upper center', ncol=2, fontsize=7)
    a.grid(axis='y', alpha=.18); a.set_axisbelow(True)
    comparisons = [(mode, ref) for mode in ('A','B') for ref in ('M0_agn','C2','C5')]
    for regime, label, color, offset in (
            ('original82_reduced','82 группы',colors[0],-.12),
            ('union80_fitted_main_sensitivity','80 компонент',colors[1],.12)):
        rows = [next(r for r in ci if r['analysis']==regime and r['mode']==mode
                     and r['comparison']=='C7 vs '+ref) for mode,ref in comparisons]
        delta=np.array([float(r['delta']) for r in rows])*100
        lo=np.array([float(r['CI95_low']) for r in rows])*100
        hi=np.array([float(r['CI95_high']) for r in rows])*100
        b.errorbar(delta, np.arange(6)+offset, xerr=[delta-lo,hi-delta], fmt='o',
                   ms=3.1, capsize=2, color=color, label=label, linewidth=.9)
    b.axvline(0, color='#777777', lw=.7, ls='--')
    b.set_yticks(np.arange(6), [f'{mode}: C7 − {ref}' for mode,ref in comparisons])
    b.invert_yaxis(); b.set_xlim(-2.1, 2.5)
    b.set_xlabel('Разность mAP50:95, п.п.')
    b.set_title('б) Парные 95%-е интервалы', fontsize=8)
    b.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5,-.2), ncol=2, fontsize=7)
    b.grid(axis='x', alpha=.18)
    fig.subplots_adjust(left=.29, right=.97, top=.95, bottom=.14, hspace=.65)
    return save(fig, 'stage2_results_column.png', (WIDTH, 5.3))


def latency(rows):
    fig, axes=plt.subplots(1,2,figsize=(WIDTH,2.4),sharey=True)
    for ax, workload, title in zip(axes,('controlled_topN','natural_GT'),('а) Контроль','б) Сцены')):
        for model,color in zip(('M0_agn','C2','C7'),('#666666','#315b7e','#b46b2a')):
            selected=sorted((r for r in rows if r['workload']==workload and r['model']==model
                             and r['median_ms'] not in ('','None')),key=lambda r:int(r['N']))
            if not selected:
                raise ValueError(f'No measured latency rows for {workload}/{model}')
            by_n={int(r['N']):r for r in selected};n=list(range(1,44))
            # Missing natural GT counts remain gaps. No smoothing or interpolation.
            med=[float(by_n[k]['median_ms']) if k in by_n else np.nan for k in n]
            p95=[float(by_n[k]['p95_ms']) if k in by_n else np.nan for k in n]
            ax.plot(n,med,color=color,lw=1,label=model)
            ax.plot(n,p95,color=color,lw=.7,ls=':',alpha=.85)
        ax.set_title(title, fontsize=8);ax.set_xticks([1,20,43]);ax.set_xlim(1,43)
        ax.grid(alpha=.18);ax.set_axisbelow(True)
    axes[0].set_ylabel('Задержка, мс');axes[0].set_xlabel('Кандидатов, N')
    axes[1].set_xlabel('GT-объектов')
    handles, labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='upper center',frameon=False,fontsize=7,
               bbox_to_anchor=(.54,.99),handlelength=1.5,columnspacing=.9)
    fig.text(.56,.81,'Линия — медиана; пунктир — p95',ha='center',fontsize=7)
    fig.subplots_adjust(left=.17,right=.98,bottom=.23,top=.72,wspace=.16)
    return save(fig,'stage2_latency_column.png',(WIDTH,2.4))


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,
        'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
        'savefig.facecolor':'white'})
    metrics_path=ROOT/'materials/stage2_results_20261214/main/metrics_detection.csv'
    ci_path=ROOT/'research/stage2_2026-12-14/reduced_analysis/additional_C5_union80_CI.csv'
    latency_path=ROOT/'materials/stage2_results_20261214/supplemental/latency_summary.csv'
    method_path=latency_path.with_name('latency_method.json')
    original_paths=[OUT/n for n in ('stage2_architecture.png','stage2_results_verified.png','stage2_latency_verified.png')]
    original_shas={str(p.relative_to(ROOT)):sha(p) for p in original_paths}
    lr=read(latency_path)
    # The supplemental exporter uses an explicit workload identifier; accept that exact value.
    workloads=sorted({r['workload'] for r in lr})
    natural=[v for v in workloads if v!='controlled_topN']
    if len(natural)!=1:raise ValueError(workloads)
    # Normalize only the identifier for drawing; saved source CSV is never changed.
    normalized=[dict(r,workload='natural_GT') if r['workload']==natural[0] else r for r in lr]
    outputs=[architecture(),results(read(metrics_path),read(ci_path)),latency(normalized)]
    assert original_shas=={str(p.relative_to(ROOT)):sha(p) for p in original_paths}
    provenance={'script':str(Path(__file__).relative_to(ROOT)), 'script_sha256':sha(Path(__file__)),
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'reproduce':'python scripts/make_teacher_column_figures.py',
        'inputs':{str(p.relative_to(ROOT)):sha(p) for p in [metrics_path,ci_path,latency_path,method_path]},
        'original_figures_unmodified':original_shas,
        'outputs':{str(p.relative_to(ROOT)):{'sha256':sha(p),'dpi':DPI,'width_inches':WIDTH} for p in outputs},
        'minimum_label_font_pt':7,'latency':{'workloads':workloads,'smoothing':False,
        'natural_missing_gt_counts':[38,41],'p95':'empirical measured quantile, not a confidence interval'},
        'attention_architecture':'Schematic C7: RGB crop, ConvNeXt-Tiny F, global pooling, two spatial softmax maps, weighted descriptors, joint CE and auxiliary BCE.'}
    EVIDENCE.mkdir(exist_ok=True,parents=True)
    (EVIDENCE/'column_figure_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'outputs':[str(p) for p in outputs],'originals_unchanged':True}))

if __name__=='__main__':main()
