#!/bin/bash
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:$LD_LIBRARY_PATH
PY=$HOME/.conda/envs/astro/bin/python
cd $HOME/project/LyC/code/analysis
run(){ echo "=== [$*] $(date +%H:%M:%S)"; $PY "$@" >/dev/null 2>&1 && echo "    OK" || echo "    FAILED"; }
run plot_absorption_channels_by_mass.py
run plot_band_resolved_escape.py
run plot_bh_activity_fesc_split.py --mass-grid
run plot_bh_activity_fesc_split.py --violin-mass-grid
run plot_budget_concentration.py
run plot_fig09c_fesc_distribution.py
run plot_fig5_fig6_catalog_style.py
run plot_mstar_ndot_redshift_sequence.py
run plot_muv_xiion_observational_axis.py
run plot_polar_escape_mu_statistics.py
run plot_property_escape_sweep_grid.py
run plot_reionization_consistency.py
run plot_representative_lyc_escape_spectra.py
echo "=== ALL DONE $(date +%H:%M:%S)"
