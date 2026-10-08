#!/usr/bin/env python3
"""Render the validated full-gas phase triptych within 2 R200."""
from pathlib import Path
import argparse
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm, ListedColormap
import numpy as np

from phase_2r200 import DEFAULT_WORK, ROOT, HERE


def states(edges, counts):
    centres=np.sqrt(edges[:-1]*edges[1:])
    usable=np.flatnonzero(centres>=.022)
    best=None
    for a in range(1,len(usable)-1):
        for b in range(a+1,len(usable)):
            groups=(usable[:a],usable[a:b],usable[b:])
            sizes=np.array([counts[g].sum() for g in groups])
            if sizes.min()<=0:
                continue
            imbalance=sizes.max()/sizes.min()
            if best is None or imbalance<best[0]:
                best=(imbalance,groups)
    if best is None:
        raise ValueError('Cannot construct three populated accretion states')
    return best[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=DEFAULT_WORK/'phase_2r200_snap121.npz')
    parser.add_argument('--output',type=Path,default=HERE/'fig21p_phase_triptych_2r200')
    parser.add_argument('--no-sync',action='store_true')
    args=parser.parse_args()
    with np.load(args.cache) as f:
        d=dict(f)
    assert bool(d['complete']) and float(d['aperture_factor'])==2.
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
        'font.size':10.,'axes.labelsize':10.4,'xtick.labelsize':8.8,'ytick.labelsize':8.8,
        'axes.linewidth':1.45,'xtick.direction':'in','ytick.direction':'in',
        'savefig.dpi':360,'pdf.fonttype':42,'ps.fonttype':42})
    groups=states(d['lam_edges'],d['n_halo'])
    m,eos,hi=[d[key].sum(axis=0) for key in ('m_shell','eos_shell','mhi_shell')]
    ph=d['ph_shell'].sum(axis=0)[1]
    ph_inner=d['ph_shell'][0,1]
    off=d['ph_offgrid'].sum(axis=0)[1]
    off_inner=d['ph_offgrid'][0,1]
    fig,axes=plt.subplots(3,3,figsize=(7.05,6.65),sharex=True,sharey=True,
        gridspec_kw=dict(wspace=.06,hspace=.06,left=.083,right=.905,bottom=.072,top=.925))
    report=['Full-snapshot periodic census at z='+f"{float(d['z']):.8f}",
        'Mass and ionization aperture: 2 R200; all gas, independent of FoF membership.',
        'LOS: stellar sources within R200, matched rays integrated to R200 and 2 R200.',
        'Nearest-cell guard: gas within 3 R200; every ray step passed coverage checks.',
        f"Halo population: {int(d['n_halo'].sum()):,}; successful LOS targets: {int(d['ph_nhalo'].sum()):,}",
        f"Off-grid mass fraction: {d['mass_offgrid'].sum()/d['mass_total'].sum():.6e}",
        f"Off-grid NHI fraction: {off.sum()/max(ph.sum()+off.sum(),1e-100):.6e}",
        'Masses use native simulation mass units; fractions and xHI are unit-independent.',
        'Each gas cell is counted in every overlapping halo aperture that contains its centre.',
        'LOS phase bins are weighted by full-population counts / sampled counts.',
        'lambda_low lambda_high Nhalo mean_NHI_R200 mean_NHI_2R200 outer_fraction']
    for c,g in enumerate(groups):
        total_m=m[g].sum(axis=0)
        eos_m=eos[g].sum(axis=0)
        non=np.maximum(total_m-eos_m,0.)
        mass_fraction=np.ma.masked_where(total_m<=0,total_m/max(total_m.sum(),1e-100))
        weights=d['n_halo'][g]/d['ph_nhalo'][g]
        path=(ph[g]*weights[:,None,None]).sum(axis=0)
        path_fraction=np.ma.masked_where(path<=0,path/max(path.sum(),1e-100))
        ion=np.ma.masked_where(non/max(non.sum(),1e-100)<=3.e-7,
                              hi[g].sum(axis=0)/np.maximum(non,1e-100))
        for r,(arr,cmap,norm) in enumerate(((mass_fraction,'viridis',LogNorm(1e-7,1e-2)),
                                          (path_fraction,'viridis',LogNorm(1e-7,1e-2)),
                                          (ion,'magma',LogNorm(1e-5,1.)))):
            mesh=axes[r,c].pcolormesh(d['logn_edges'],d['logT_edges'],arr,
                                     cmap=cmap,norm=norm,shading='flat',rasterized=True)
            if c==2:
                pos=axes[r,c].get_position()
                cb=fig.colorbar(mesh,cax=fig.add_axes([.915,pos.y0,.022,pos.height]))
                cb.set_label(('gas mass fraction',r'share of $N_{\rm HI}^{\rm LOS}$',r'$x_{\rm HI}$')[r],fontsize=9.2,labelpad=4)
                cb.ax.tick_params(labelsize=8.2)
                cb.outline.set_linewidth(.8)
            axes[r,c].axvline(-.973,color='.15',lw=.9,ls=(0,(3.2,2.2)),zorder=4,
                path_effects=[pe.withStroke(linewidth=2.4,foreground='white')])
            axes[r,c].tick_params(which='both',direction='in',top=False,right=False,color='white')
            axes[r,c].tick_params(which='major',length=4.6,width=1.05)
        grey=(eos_m>non)&(eos_m/max(total_m.sum(),1e-100)>3.e-7)
        if grey.any():
            axes[2,c].pcolormesh(d['logn_edges'],d['logT_edges'],
                np.ma.masked_where(~grey,np.ones_like(total_m)),cmap=ListedColormap(['#c8c8c8']),
                vmin=0,vmax=1,shading='flat',rasterized=True)
        pop=int(d['n_halo'][g].sum())
        nhi2=((ph[g].sum(axis=(-2,-1))+off[g])*weights).sum()/pop
        nhi1=((ph_inner[g].sum(axis=(-2,-1))+off_inner[g])*weights).sum()/pop
        exponent=int(np.floor(np.log10(max(nhi2,1e-100))))
        axes[1,c].annotate(rf'$\langle N_{{\rm HI}}^{{\rm LOS}}\rangle={nhi2/10.**exponent:.1f}\times10^{{{exponent}}}\,{{\rm cm^{{-2}}}}$',
            (.965,.045),xycoords='axes fraction',ha='right',va='bottom',fontsize=8.2,
            path_effects=[pe.withStroke(linewidth=2.6,foreground='white')])
        lo,high=d['lam_edges'][g[0]],d['lam_edges'][g[-1]+1]
        axes[0,c].set_title(rf'$\lambda_{{\rm Edd}}={lo:.3f}$--${high:.3f}$'+'\n'+rf'$N_{{\rm halo}}={pop:,}$',fontsize=9.,pad=4)
        report.append(f'{lo:.8f} {high:.8f} {pop} {nhi1:.8e} {nhi2:.8e} {(nhi2-nhi1)/nhi2:.8f}')
        axes[2,c].set_xlabel(r'$\log_{10} n_{\rm H}\ [{\rm cm^{-3}}]$')
    for r in range(3):
        axes[r,0].set_ylabel(r'$\log_{10} T\ [{\rm K}]$')
    axes[0,0].annotate(rf'$z={float(d["z"]):.2f}$'+'\n'+r'$r\leq2R_{200}$',(.955,.945),
        xycoords='axes fraction',ha='right',va='top',fontsize=9.6,
        path_effects=[pe.withStroke(linewidth=2.6,foreground='white')])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'):
        fig.savefig(args.output.with_suffix('.'+ext))
    plt.close(fig)
    args.output.with_suffix('.txt').write_text('\n'.join(report)+'\n')
    if not args.no_sync:
        for directory in (HERE,ROOT/'text/fig'):
            directory.mkdir(parents=True,exist_ok=True)
            for ext in ('pdf','png'):
                dst=directory/f'fig21p_phase_triptych.{ext}'
                backup=directory/f'fig21p_phase_triptych_before_2r200.{ext}'
                if dst.exists() and not backup.exists():
                    shutil.copy2(dst,backup)
                shutil.copy2(args.output.with_suffix('.'+ext),dst)
        shutil.copy2(args.output.with_suffix('.txt'),DEFAULT_WORK/'result_summary.txt')
    print('\n'.join(report),flush=True)
    print(f'[write] {args.output}.pdf',flush=True)


if __name__=='__main__':
    main()
