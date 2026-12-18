import os
import argparse
import sys
import pickle
from tqdm import trange 
from itertools import product

from astropy.cosmology import Planck15
from astropy import units as u
import numpy as np
from scipy import special, stats
from scipy.spatial import Delaunay
from scipy.interpolate import InterpolatedUnivariateSpline as spline
import matplotlib.pyplot as plt

from run import make_valid_delaunay, set_priors
from local_utils import delaunaytor
from popsummary.popresult import PopulationResult



z_max = 2.5
z_anchors = np.linspace(0, z_max, 1_000)
dVc_anchors = 4 * np.pi * Planck15.differential_comoving_volume(z_anchors).to(u.Gpc**3 / u.sr).value
dVc_spline = spline(z_anchors, dVc_anchors)

def z_pdf_not_norm(z, kappa):
    return (1 + z) ** (kappa - 1) * dVc_spline(z)

kappas_anchors = np.linspace(-3, 9, 1_000)
norms_anchors = np.array([
    np.trapezoid(
        x=z_anchors,
        y=z_pdf_not_norm(z_anchors,k)
    )
    for k in kappas_anchors
])
norms_spline = spline(kappas_anchors, norms_anchors)

def z_log_pdf(z, kappa, z_max=z_max):
    out_bounds = z > z_max
    p_of_z = z_pdf_not_norm(z, kappa) / norms_spline(kappa)
    return np.where(out_bounds, -1e300, np.log(p_of_z))



def make_some_checks(triangulations_prior, 
                     m1_min, m1_max,
                     q_min, q_max,
                     Tobs, plot_dir='./',
                     ):
    """
    """
    #####################################
    # Plotting parameters
    fs = 12
    lw = 1.4
    plt.rcParams['font.size']=fs
    plt.rcParams['font.family']='serif'
    plt.rcParams['font.serif']='cmr10'
    plt.rcParams['mathtext.fontset']='cm'
    plt.rcParams['axes.unicode_minus']=False
    plt.rcParams['axes.formatter.use_mathtext']=True
    plt.rcParams['lines.linewidth']=lw
    plt.rcParams['xtick.labelsize']=fs
    plt.rcParams['ytick.labelsize']=fs
    plt.rcParams['legend.fontsize']=.9*fs

    m1_grid = np.linspace(m1_min, m1_max, 148)
    q_grid = np.linspace(q_min, q_max, 101)
    dm1 = m1_grid[1] - m1_grid[0]
    dq = q_grid[1] - q_grid[0]

    ## True population ##
    gwtc5 = '/home/tristan-bruel/Documents/Science/LVK/gwtc5'
    zeval = 0.2
    spm_color = '#CD5C5C'
    wpm_color = '#2C5AA0'

    ## DEFAULT PARAMETRIC MODEL ##
    strong_bbh_O4b = PopulationResult(fname=f'{gwtc5}/popsummary_files/gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5')
    strong_bbh_O4b_z_grid, strong_bbh_O4b_Rz = strong_bbh_O4b.get_rates_on_grids('redshift')
    strong_bbh_O4b_z_grid = strong_bbh_O4b_z_grid.reshape((strong_bbh_O4b_z_grid.size, ))
    strong_bbh_O4b_m1_grid, strong_bbh_O4b_Rm1 = strong_bbh_O4b.get_rates_on_grids('mass_1')
    strong_bbh_O4b_m1_grid = strong_bbh_O4b_m1_grid.reshape((strong_bbh_O4b_m1_grid.size, ))
    strong_bbh_O4b_q_grid, strong_bbh_O4b_Rq = strong_bbh_O4b.get_rates_on_grids('mass_ratio')
    strong_bbh_O4b_q_grid = strong_bbh_O4b_q_grid.reshape((strong_bbh_O4b_q_grid.size, ))
    redshift_factor_strong_bbh_o4b = (1 + zeval)**(strong_bbh_O4b.get_hyperparameter_samples(hyperparameters=['lamb']))

    ## Prior at chi_eff=0.1 ##
    chieff_eval = 0.1
    X0, Y0, Z0 = np.meshgrid(m1_grid, q_grid, np.array([chieff_eval]))
    grid0 = np.c_[X0.ravel(), Y0.ravel(), Z0.ravel()]
    log_d2N_prior = np.zeros((len(triangulations_prior), grid0.shape[0]))
    kappas_prior = np.zeros((len(triangulations_prior), grid0.shape[0]))
    print('Computing prior rates over a grid...')
    for ind in trange(len(triangulations_prior)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(triangulations_prior[ind])
        log_d2N_prior[ind] = this_delo.interpolate(grid0)
        kappas_prior[ind] = this_delo.interpolate_kappas(grid0)
    log_d2N_prior = log_d2N_prior.reshape(len(triangulations_prior), q_grid.shape[0], m1_grid.shape[0])
    kappas_prior = kappas_prior.reshape(len(triangulations_prior), q_grid.shape[0], m1_grid.shape[0])
    # temporary fix
    kappas_prior[kappas_prior<-3] = -3
    kappas_prior[kappas_prior>9] = 9
    
    ## Plot number of events ##
    bins = np.linspace(0,10,101)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))

    zeval = 0.2
    toRate_at_zeval = np.array([
        np.exp(z_log_pdf(zeval, kap))
            for kap in strong_bbh_O4b.get_hyperparameter_samples(hyperparameters=['lamb'])
    ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)
    strong_bbh_O4b_Nm1 = redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rm1 /toRate_at_zeval
    strong_bbh_O4b_Nq = redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rq /toRate_at_zeval
    Nevents_gwtc5 = np.sum(strong_bbh_O4b_Nm1, axis=1) *(strong_bbh_O4b_m1_grid[1]-strong_bbh_O4b_m1_grid[0])
    test = np.sum(strong_bbh_O4b_Nq, axis=1) *(strong_bbh_O4b_q_grid[1]-strong_bbh_O4b_q_grid[0])
    hist, _ = np.histogram(np.log10(Nevents_gwtc5), bins=bins, density=True)
    ax.stairs(hist, bins,
              color=spm_color, fill=False,
              label='Default BBH, GWTC-5.0',
              )

    estimated_num_events = np.sum(np.exp(log_d2N_prior), axis=(1,2)) *dq *dm1
    hist, _ = np.histogram(np.log10(estimated_num_events), bins=bins, density=True)
    ax.stairs(hist, bins,
              color="forestgreen", alpha=0.25,
              label='Prior',
              )
    #ax.axvline(Nevents, color='r')
    ax.set_xlabel('log(Estimated total number of events)')
    #ax.set_xscale('log')
    #ax.set_xlim(xmin=1e-2,xmax=1e2)
    ax.set_ylabel('pdf')
    ax.legend(loc='best')
    ax.set_box_aspect(1)

    filename = os.path.join(plot_dir, 'prior_Nevents.png')
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    
    ## Marginal distributions ##
    toRate_at_zeval = np.array([
        np.exp(z_log_pdf(zeval, kap))
            for kap in kappas_prior
    ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)


    ## Primary mass ##
    dRdm1_prior_zeval = np.sum(np.exp(log_d2N_prior) *toRate_at_zeval, axis=1) *dq
    low_dRdm1_prior = np.quantile(dRdm1_prior_zeval, 0.05, axis=0)
    median_dRdm1_prior = np.quantile(dRdm1_prior_zeval, 0.5, axis=0)
    high_dRdm1_prior = np.quantile(dRdm1_prior_zeval, 0.95, axis=0)

    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    redshift_factor_strong_bbh_o4b = (1 + zeval)**(strong_bbh_O4b.get_hyperparameter_samples(hyperparameters=['lamb']))
    ax.plot(strong_bbh_O4b_m1_grid, np.quantile(redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rm1, 0.5, axis=0),
            color=spm_color, label='Default BBH, GWTC-5.0', lw=1.5, zorder=5)
    ax.fill_between(strong_bbh_O4b_m1_grid,
            np.quantile(redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rm1, 0.05, axis=0),
            np.quantile(redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rm1, 0.95, axis=0),
            color=spm_color, edgecolor=None, alpha=0.5, zorder=5)

    ax.plot(m1_grid, median_dRdm1_prior, color="forestgreen", alpha=0.5)
    ax.fill_between(m1_grid, low_dRdm1_prior, high_dRdm1_prior,
                    color="forestgreen", alpha=0.25,
                    label='Prior',
                    )
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xmin=m1_min, xmax=m1_max)
    ax.set_xticks(np.linspace(0,m1_max,int(m1_max/15)+1))
    ax.set_ylabel(r'$\mathrm{d}\mathcal{R}/\mathrm{d}m_1\ [\mathrm{Gpc}^{-3}\mathrm{yr}^{-1}\mathrm{M}_\odot^{-1}]$')
    ax.set_yscale('log')
    ax.set_ylim(ymin=1e-9,ymax=1e3)
    ax.legend(loc='best')
    ax.set_box_aspect(1)

    filename = os.path.join(plot_dir, 'prior_dRdm1.png')
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    # dN/dm1
    dNdm1_prior = np.sum(np.exp(log_d2N_prior), axis=1) *dq
    low_dNdm1_prior = np.quantile(dNdm1_prior, 0.05, axis=0)
    median_dNdm1_prior = np.quantile(dNdm1_prior, 0.5, axis=0)
    high_dNdm1_prior = np.quantile(dNdm1_prior, 0.95, axis=0)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    ax.plot(strong_bbh_O4b_m1_grid, np.quantile(strong_bbh_O4b_Nm1, 0.5, axis=0),
            color=spm_color, label='Default BBH, GWTC-5.0', lw=1.5, zorder=5)
    ax.fill_between(strong_bbh_O4b_m1_grid,
            np.quantile(strong_bbh_O4b_Nm1, 0.05, axis=0),
            np.quantile(strong_bbh_O4b_Nm1, 0.95, axis=0),
            color=spm_color, edgecolor=None, alpha=0.5, zorder=5)

    ax.plot(m1_grid, median_dNdm1_prior, color="forestgreen", alpha=0.5)
    ax.fill_between(m1_grid, low_dNdm1_prior, high_dNdm1_prior,
                    color="forestgreen", alpha=0.25,
                    label='Prior',
                    )
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xmin=m1_min, xmax=m1_max)
    ax.set_xticks(np.linspace(0,m1_max,int(m1_max/15)+1))
    ax.set_ylabel(r'$\mathrm{d}\mathcal{N}/\mathrm{d}m_1\ [\mathrm{M}_\odot^{-1}]$')
    ax.set_yscale('log')
    ax.set_ylim(ymin=1e-6,ymax=1e6)
    ax.legend(loc='best')
    ax.set_box_aspect(1)

    filename = os.path.join(plot_dir, 'prior_dNdm1.png')
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)



    ## Mass ratio ##
    dRdq_prior_zeval = np.sum(np.exp(log_d2N_prior) *toRate_at_zeval, axis=2) *dm1
    low_dRdq_prior = np.quantile(dRdq_prior_zeval, 0.05, axis=0)
    median_dRdq_prior = np.quantile(dRdq_prior_zeval, 0.5, axis=0)
    high_dRdq_prior = np.quantile(dRdq_prior_zeval, 0.95, axis=0)

    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    ax.plot(strong_bbh_O4b_q_grid, np.quantile(redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rq, 0.5, axis=0),
            color=spm_color, label='Default BBH, GWTC-5.0', lw=1.5, zorder=5)
    ax.fill_between(strong_bbh_O4b_q_grid,
            np.quantile(redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rq, 0.05, axis=0),
            np.quantile(redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rq, 0.95, axis=0),
            color=spm_color, edgecolor=None, alpha=0.5, zorder=5)

    ax.plot(q_grid, median_dRdq_prior, color="forestgreen", alpha=0.5)
    ax.fill_between(q_grid, low_dRdq_prior, high_dRdq_prior,
                    color="forestgreen", alpha=0.25,
                    label='Prior',
                    )
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xmin=q_min, xmax=q_max)
    ax.set_xticks(np.linspace(0,1,6))
    ax.set_ylabel(r'$\mathrm{d}\mathcal{R}/\mathrm{d}q\ [\mathrm{Gpc}^{-3}\mathrm{yr}^{-1}]$')
    ax.set_yscale('log')
    ax.set_ylim(ymin=1e-6,ymax=1e6)
    ax.legend(loc='best')
    ax.set_box_aspect(1)

    filename = os.path.join(plot_dir, 'prior_dRdq.png')
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    # dN/dq
    dNdq_prior = np.sum(np.exp(log_d2N_prior), axis=2) *dm1
    low_dNdq_prior = np.quantile(dNdq_prior, 0.05, axis=0)
    median_dNdq_prior = np.quantile(dNdq_prior, 0.5, axis=0)
    high_dNdq_prior = np.quantile(dNdq_prior, 0.95, axis=0)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    ax.plot(strong_bbh_O4b_q_grid, np.quantile(strong_bbh_O4b_Nq, 0.5, axis=0),
            color=spm_color, label='Default BBH, GWTC-5.0', lw=1.5, zorder=5)
    ax.fill_between(strong_bbh_O4b_q_grid,
            np.quantile(strong_bbh_O4b_Nq, 0.05, axis=0),
            np.quantile(strong_bbh_O4b_Nq, 0.95, axis=0),
            color=spm_color, edgecolor=None, alpha=0.5, zorder=5)

    ax.plot(q_grid, median_dNdq_prior, color="forestgreen", alpha=0.5)
    ax.fill_between(q_grid, low_dNdq_prior, high_dNdq_prior,
                    color="forestgreen", alpha=0.25,
                    label='Prior',
                    )
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xmin=q_min, xmax=q_max)
    ax.set_xticks(np.linspace(0,1,6))
    ax.set_ylabel(r'$\mathrm{d}\mathcal{N}/\mathrm{d}q$')
    ax.set_yscale('log')
    ax.set_ylim(ymin=1e-3,ymax=1e9)
    ax.legend(loc='best')
    ax.set_box_aspect(1)

    filename = os.path.join(plot_dir, 'prior_dNdq.png')
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)




##################################################################
### Run it!
###
##################################################################
if __name__ == "__main__":

    work_dir = './'
    data_dir = os.path.join(work_dir,'data')
    plot_dir = os.path.join(work_dir,'plots')

    # Define command line options
    parser = argparse.ArgumentParser()
    # Prior range
    parser.add_argument("--m1min", dest='m1_min', help="Lower range of the primary mass distribution", type=float, default=3.0)
    parser.add_argument("--m1max", dest='m1_max', help="Upper range of the primary mass distribution", type=float, default=150.0)
    parser.add_argument("--qmin", dest='q_min', help="Lower range of the mass ratio distribution", type=float, default=0.0)
    parser.add_argument("--qmax", dest='q_max', help="Upper range of the mass ratio distribution", type=float, default=1.0)
    parser.add_argument("--chieffmin", dest='chieff_min', help="Lower range of the effective spin magnitude distribution", type=float, default=-1.0)
    parser.add_argument("--chieffmax", dest='chieff_max', help="Upper range of the effective spin magnitude distribution", type=float, default=1.0)
    parser.add_argument("--wmin", dest='w_min', help="Lower range of the uniform distribution for the weights of vertices", type=int, default=-20)
    parser.add_argument("--wmax", dest='w_max', help="Upper range of the uniform distribution for the weights of vertices", type=int, default=15)
    parser.add_argument("--kappamin", dest='kmin', help="Lower range of the uniform distribution for kappa at each vertice", type=int, default=-3)
    parser.add_argument("--kappamax", dest='kmax', help="Upper range of the uniform distribution for kappa at each vertice", type=int, default=9)
    # Number of triangulations to samples from priors
    parser.add_argument("--priors", dest='Npriors', help="Number of prior triangulations", type=int, default=1_000)
    # Show the plots
    parser.add_argument("-p", dest='show_plots', action='store_true', help="Show plots")
    args = parser.parse_args()

    # READ data and injections 
    parameter_keys = ["m1", "z", "q", "chi_eff"]
    data_file = np.load("../../gwax_samples/gwtc5_samples_chieff.npz")
    observed_events = np.vstack([data_file[key + "s"] for key in parameter_keys]).T
    event_logpriors = np.log(data_file["priors"])
    num_events = int(data_file["nevents"])
    num_samples = int(data_file["nsamples"])
    print(  
        f"Running with {num_events} events × {num_samples} samples = {num_events*num_samples} total samples"
    )
    barycenters = observed_events.reshape(num_events, num_samples, len(parameter_keys)).mean(axis=1)

    injections_file = np.load("../../gwax_samples/gwtc5_injections_full_chieff.npz")
    Tobs = injections_file['analysis_time'] # in years


    m1_min, m1_max, q_min, q_max, chieff_min, chieff_max = \
            args.m1_min, args.m1_max, args.q_min, args.q_max, args.chieff_min, args.chieff_max
    corners = np.array([
        [m1_min, q_min, chieff_min],
        [m1_min, q_min, chieff_max],
        [m1_min, q_max, chieff_min],
        [m1_min, q_max, chieff_max],
        [m1_max, q_min, chieff_min],
        [m1_max, q_min, chieff_max],
        [m1_max, q_max, chieff_min],
        [m1_max, q_max, chieff_max],
    ])


    branch_names = ["tri", "corner_w", "corner_kappa"]
    ndims = dict(zip(branch_names, [5, 8, 8]))
    nleaves_min = dict(zip(branch_names, [4, 1, 1]))
    nleaves_max = dict(zip(branch_names, [100, 1, 1]))

    # Load triangulations from prior
    priors = set_priors(corners, w_min=args.w_min, w_max=args.w_max)
    filename = 'prior_triangulations.npy'
    outfile_prior = os.path.join(data_dir, filename)
    if not os.path.exists(outfile_prior):
        print('Computing prior triangulations')
        triangulations_prior = np.zeros(args.Npriors, dtype='object')
        for t in trange(len(triangulations_prior)):
            Nstart = np.random.randint(nleaves_min['tri'], nleaves_max['tri'])
            init_proposal = {
                    "tri": np.c_[
                        make_valid_delaunay(
                            barycenters[:, (0,2,3)],
                            Nstart,
                            corners,
                        ),
                        priors["tri"][ndims['tri']-2].rvs(size=Nstart),
                        priors["tri"][ndims['tri']-1].rvs(size=Nstart),
                    ]
                } | {
                    branch: np.array(
                        [
                            priors[branch][dim_indx].rvs()
                            for dim_indx in range(ndims[branch])
                        ]
                    ).squeeze()
                    for branch in priors
                    if branch != "tri"
                }
            triangulations_prior[t] = np.vstack([
                init_proposal['tri'], 
                np.c_[corners,init_proposal['corner_w'].T,init_proposal['corner_kappa'].T],
                ])
        np.save(outfile_prior, triangulations_prior)
    else:
        print('Loading prior triangulations from', outfile_prior)
        triangulations_prior = np.load(outfile_prior, allow_pickle=True)


    make_some_checks(triangulations_prior, 
                     m1_min, m1_max,
                     q_min, q_max,
                     Tobs, plot_dir=plot_dir,
                     )
    if args.show_plots:
        plt.show()
