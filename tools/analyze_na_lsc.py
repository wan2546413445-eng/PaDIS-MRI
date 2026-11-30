"""Measure whole-kernel response using the Gram matrix of the three learned bases."""
import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch
from deploy_na_lsc import layers


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    with args.snapshot.open('rb') as f:
        net = pickle.load(f)['ema'].eval().to(args.device)
    out = args.snapshot.parent / (args.snapshot.stem + '-noise-response')
    out.mkdir(exist_ok=True)
    sigma = torch.logspace(torch.tensor(.003).log10().item(), 0, 100, device=args.device)
    emb = net.model.noise_embedding(sigma.log()/4)
    rows = []
    for name, m in layers(net):
        stage, block = name.split('.')[-3:-1]
        kernels = torch.stack([m.weight, m.difference_kernel('fdc'), m.difference_kernel('sdc')]).flatten(1).double()
        gram = kernels @ kernels.T
        coeff = (1 + m.noise_affine(emb)).double()
        v = torch.cat([torch.ones_like(coeff[:, :1]), coeff], dim=1)
        def norms(u):
            return ((u @ gram) * u).sum(1).clamp_min(0).sqrt()
        total = norms(v)
        rel = norms(v-v[:1]) / total[0]
        f, s = gram.diag()[1:].sqrt().tolist()
        for sig, (a,b), eff, change in zip(sigma.tolist(), coeff.tolist(), total.tolist(), rel.tolist()):
            rows.append((name,stage,int(block.split('x')[0]),sig,a,b,f,s,abs(a)*f,abs(b)*s,eff,change))
    df = pd.DataFrame(rows, columns='layer_name stage nominal_resolution sigma fdc_coefficient sdc_coefficient fdc_kernel_norm sdc_kernel_norm effective_fdc_norm effective_sdc_norm effective_kernel_norm relative_kernel_change'.split())
    df.to_csv(out/'noise_response_per_layer.csv',index=False)
    stats = df.groupby(['stage','nominal_resolution','sigma']).mean(numeric_only=True).reset_index()
    stats.to_csv(out/'noise_response_summary.csv',index=False)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif']})
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax, metric in zip(axes.flat, ['fdc_coefficient','sdc_coefficient','relative_kernel_change','effective_fdc_norm','effective_sdc_norm','effective_kernel_norm']):
        for (stage,res),g in stats.groupby(['stage','nominal_resolution']):
            ax.semilogx(g.sigma,g[metric],label=f'{stage} {res}')
        ax.set(xlabel='Noise level σ',ylabel=metric.replace('_',' '))
    axes.flat[0].legend(fontsize=7)
    for ext in ('pdf','png'):
        fig.savefig(out/f'noise_response.{ext}',dpi=200)
    print(out)


if __name__ == '__main__':
    main()
