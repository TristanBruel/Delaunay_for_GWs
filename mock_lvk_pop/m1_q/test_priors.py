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
from likelihoods import MQDelaunay
from local_utils import delaunaytor
from popsummary.popresult import PopulationResult
import utils




def make_some_checks(params, priors, 
                     m1_min, m1_max,
                     q_min, q_max,
                     Nevents, plot_dir='./',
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

    m1_grid = np.linspace(m1_min, m1_max, 150)
    q_grid = np.linspace(q_min, q_max, 101)
    X, Y = np.meshgrid(m1_grid, q_grid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dm1 = m1_grid[1] - m1_grid[0]
    dq = q_grid[1] - q_grid[0]

    ## True population ##
    # primary mass
    m1g=np.linspace(params['m1_low'],params['m1_high'],1001)
    pdfs_m1=utils.p_m1(m1g,
                       params['alpha_1'], params['alpha_2'], params['m_break'], params['m1_low'], params['m1_high'],
                       params['mu_1'], params['sigma_1'],
                       params['mu_2'], params['sigma_2'],
                       params['lamda_0'], params['lamda_1'],
                       params['delta_m1'], norm=False,
                      )
    pdfs_m1 /= np.trapezoid(x=m1g, y=pdfs_m1)
    # redshift evolution
    zmax=1.5
    zg=np.linspace(0,zmax,1000)
    dVc=np.copy(Planck15.differential_comoving_volume(zg))*4.*np.pi
    dVc_spl=spline(zg,dVc)
    pdfs_z=utils.z_pdf(zg, params['kappa'], dVc_spl, zmax)
    # mass ratio
    qg=np.linspace(0,1,999)
    def pdf_q_m1(q, m1, betaq, mmin):
        norm = (1-(mmin/m1)**(betaq+1)) /(betaq+1)
        return np.where(q>mmin/m1, q**betaq /norm, 0)
    #pdfs_q_m1 = np.array([
    #    utils.pdf_q_no_gap(qg, m1,  m_min=params['m1_low'], betaq=params['betaq'],norm=True)
    #    for m1 in m1g
    pdfs_q_m1 = np.array([
        pdf_q_m1(qg, m1, params['betaq'], params['m1_low'])
        for m1 in m1g
    ])
    pdfs_q = np.trapezoid(x=m1g, y=pdfs_q_m1*pdfs_m1[:,None], axis=0)
    pdfs_q /= np.trapezoid(x=qg, y=pdfs_q)

    ## Prior rate ##
    log_d2N_prior = np.zeros((len(priors), grid.shape[0]))
    print('Computing prior rates over a grid...')
    for ind in trange(len(priors)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(priors[ind])
        log_d2N_prior[ind] = this_delo.interpolate(grid)
    log_d2N_prior = log_d2N_prior.reshape(len(priors), q_grid.shape[0], m1_grid.shape[0])
    estimated_num_events = np.sum(np.exp(log_d2N_prior), axis=(1,2)) *dq *dm1
    
    ## Plot number of events from prior triangulations ##
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    bins = np.logspace(0,6,50)
    hist, _ = np.histogram(estimated_num_events, bins=bins)
    ax.stairs(hist, bins,
              color="forestgreen", alpha=0.25,
              )
    ax.axvline(Nevents, color='r')
    ax.set_xlabel('Estimated total number of events')
    ax.set_xscale('log')
    #ax.set_xlim(xmin=1e-2,xmax=1e2)
    ax.set_ylabel('N')
    ax.set_box_aspect(1)

    filename = os.path.join(plot_dir, 'prior_Nevents.png')
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    
    ## Marginal distributions ##
    dNdm1_prior = np.sum(np.exp(log_d2N_prior), axis=1) *dq
    dNdq_prior = np.sum(np.exp(log_d2N_prior), axis=2) *dm1

    
    ## Primary mass ##
    low_dNdm1_prior = np.quantile(dNdm1_prior, 0.05, axis=0)
    median_dNdm1_prior = np.quantile(dNdm1_prior, 0.5, axis=0)
    high_dNdm1_prior = np.quantile(dNdm1_prior, 0.95, axis=0)

    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    ax.plot(m1g, Nevents *pdfs_m1,
            color='firebrick',
            label='Real population',
            )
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
    low_dNdq_prior = np.quantile(dNdq_prior, 0.05, axis=0)
    median_dNdq_prior = np.quantile(dNdq_prior, 0.5, axis=0)
    high_dNdq_prior = np.quantile(dNdq_prior, 0.95, axis=0)

    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    ax.plot(qg, Nevents *pdfs_q,
            color='firebrick',
            label='Real population',
            )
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
    parser.add_argument("--wmin", dest='w_min', help="Lower range of the uniform distribution for the weights of vertices", type=int, default=-20)
    parser.add_argument("--wmax", dest='w_max', help="Upper range of the uniform distribution for the weights of vertices", type=int, default=15)
    # Number of triangulations to samples from priors
    parser.add_argument("--priors", dest='Npriors', help="Number of prior triangulations", type=int, default=1_000)
    # Random seed for mock population
    parser.add_argument("--seed", dest='seed', help="Random seed that was used to generate the mock gw events", type=int, default=1)
    # Number of detected events
    parser.add_argument("--events", dest='Nevents', help="Number of detected events", type=int, default=128)
    # Show the plots
    parser.add_argument("-p", dest='show_plots', action='store_true', help="Show plots")
    args = parser.parse_args()

    # READ data and injections
    parameter_keys = ["m1", "z", "q"]
    filename = '../datasets/samples_no_mass_gap_pop_%i_evs_3194_samples_sample_in_q_zmax_1.5_seed_%s.npz' %(args.Nevents,args.seed)
    data_file = np.load(filename)
    observed_events = np.vstack([data_file[key + "s"] for key in parameter_keys]).T
    event_logpriors = np.log(data_file["priors"])
    num_events = int(data_file["nevents"])
    num_samples = int(data_file["nsamples"])
    num_draws = int(data_file["ndraws"])
    print(
        f"Running with {num_events} events × {num_samples} samples = {num_events*num_samples} total samples"
    )
    print(
        f"This correspond to a total number of {num_draws} events in the considered volume"
    )
    barycenters = observed_events.reshape(num_events, num_samples, len(parameter_keys)).mean(axis=1)


    m1_min, m1_max, q_min, q_max = \
            args.m1_min, args.m1_max, args.q_min, args.q_max
    corners = np.array([
        [m1_min, q_min],
        [m1_min, q_max],
        [m1_max, q_min],
        [m1_max, q_max],
    ])


    branch_names = ["tri", "corner_w", "kappa"]
    ndims = dict(zip(branch_names, [3, 4, 1]))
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
                            barycenters[:, (0,2)],
                            Nstart,
                            corners,
                        ),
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
            triangulations_prior[t] = np.vstack([init_proposal['tri'], np.c_[corners,init_proposal['corner_w'].T]])
        np.save(outfile_prior, triangulations_prior)
    else:
        print('Loading prior triangulations from', outfile_prior)
        triangulations_prior = np.load(outfile_prior, allow_pickle=True)


    ## Load hyperparameters used to generate mock population ##
    gwtc4 = '/home/tristan-bruel/Documents/Science/LVK/gwtc4'
    filename = os.path.join(gwtc4,'data_release/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5')
    result = PopulationResult(fname=filename)
    hyper_samples=result.get_hyperparameter_samples(hyperparameters=['alpha_1', 'alpha_2', 'break_mass', 'mlow_1', 'mpp_1', 'sigpp_1', 'mpp_2', 'sigpp_2', 'lam_0', 'lam_1', 'delta_m_1', 'lamb', 'beta'])
    params={}
    id_sample=-3
    ## Primary mass distribution
    # power-law
    params['alpha_1']=hyper_samples[id_sample,0]
    params['alpha_2']=hyper_samples[id_sample,1]
    params['m_break']=hyper_samples[id_sample,2]
    params['m1_low']=hyper_samples[id_sample,3]
    params['m1_high']=200.
    # peak 1
    params['mu_1']=hyper_samples[id_sample,4]
    params['sigma_1']=hyper_samples[id_sample,5]
    # peak 2
    params['mu_2']=hyper_samples[id_sample,6]
    params['sigma_2']=hyper_samples[id_sample,7]
    # mixing fracions
    params['lamda_0']=hyper_samples[id_sample,8]
    params['lamda_1']=hyper_samples[id_sample,9]
    # tapering
    params['delta_m1']=hyper_samples[id_sample,10]
    ## Redshift evolution
    params['kappa']=hyper_samples[id_sample,11]
    ## Mass ratio distribution
    params['betaq']=hyper_samples[id_sample,12]

    make_some_checks(params, triangulations_prior, 
                     m1_min, m1_max,
                     q_min, q_max,
                     Nevents=num_draws, plot_dir=plot_dir,
                     )
    if args.show_plots:
        plt.show()
