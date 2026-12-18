import numpy as np
import pickle
from itertools import product
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy import stats, special
from scipy.spatial import Delaunay
from scipy.stats import gaussian_kde
from scipy.interpolate import InterpolatedUnivariateSpline as spline
from local_utils import delaunaytor
from popsummary.popresult import PopulationResult
from run import set_priors, make_valid_delaunay
from likelihoods import MQDelaunay
import utils
from astropy.cosmology import Planck15

import os
import argparse
from tqdm import trange, tqdm
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



def kl_divergence_kde_p_known_q(p_samples, q_pdf, base=np.e, bandwidth='scott'):
    """
    Estimate KL divergence D_KL(P || Q) where:
      - P is only known via samples (estimated with KDE)
      - Q is known analytically via q_pdf(x)
    Parameters:
        p_samples (array): 1D array of samples from P
        q_pdf (function): function that returns q(x) given x
        base (float): logarithm base (e.g., np.e or 2)
        bandwidth: bandwidth for KDE (default: 'scott')
    Returns:
        float: Estimated KL divergence D_KL(P || Q)
    """
    p_samples = np.asarray(p_samples)
    kde = gaussian_kde(p_samples, bw_method=bandwidth)
    # Evaluate both p(x) and q(x) at the sample points
    p_kde_vals = kde(p_samples)
    q_vals = q_pdf *np.ones_like(p_samples)
    # Avoid division by zero or log(0)
    epsilon = 1e-12
    p_kde_vals = np.clip(p_kde_vals, epsilon, None)
    q_vals = np.clip(q_vals, epsilon, None)
    log_ratio = np.log(p_kde_vals / q_vals)
    kl = np.mean(log_ratio)
    return kl / np.log(base)


def pdf_q_m1(q, m1, betaq, mmin):
    norm = (1-(mmin/m1)**(betaq+1)) /(betaq+1)
    return np.where(q>mmin/m1, q**betaq /norm, 0)



def params_mock_pop():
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

    """
    m1g=np.linspace(params['m1_low']+0.01, params['m1_high'], 101)
    pdfs_m1=utils.p_m1(m1g,
                       params['alpha_1'], params['alpha_2'], params['m_break'], params['m1_low'], params['m1_high'],
                       params['mu_1'], params['sigma_1'],
                       params['mu_2'], params['sigma_2'],
                       params['lamda_0'], params['lamda_1'],
                       params['delta_m1'], norm=False,
                      )
    pdfs_m1 /= np.trapezoid(x=m1g, y=pdfs_m1)

    zmax=2.5
    zg=np.linspace(0,zmax,100)
    dVc=np.copy(Planck15.differential_comoving_volume(zg))*4.*np.pi
    dVc_spl=spline(zg,dVc)
    pdfs_z=utils.z_pdf(zg, params['kappa'], dVc_spl, zmax)

    qg=np.linspace(0,1,99)
    pdfs_q_m1 = np.array([
        pdf_q_m1(qg, m1, params['betaq'], params['m1_low'])
        for m1 in m1g
    ])
    pdfs_q = np.trapezoid(x=m1g, y=pdfs_q_m1*pdfs_m1[:,None], axis=0)
    pdfs_q /= np.trapezoid(x=qg, y=pdfs_q)
    """

    return params


def initial_delaunay_proposal(event_barycenters, corners, nstart,
                              priors, ndims,
                              ):
    """
    """
    test = make_valid_delaunay(event_barycenters, num_vertices=nstart, corners=corners)
    init_proposal = {"tri": np.c_[test, priors["tri"][2].rvs(nstart)]
                     } | {
                        branch: np.array(
                            [priors[branch][dim_indx].rvs() for dim_indx in range(ndims[branch])]).squeeze()
                        for branch in priors if branch != "tri"
                        }
    return init_proposal



def plot_delaunay(event_barycenters, delaunay_proposal, corners, wmin, wmax,
                  title, outfile,
                  ):
    """
    Plot events and a proposal of Delaunay triangulation scheme.
    """
    vertices = np.vstack([delaunay_proposal['tri'][:,:2], corners])
    weights = np.concatenate([delaunay_proposal['tri'][:,2], delaunay_proposal['corner_w'][0]])
    d = Delaunay(vertices)

    #####################################
    # Plotting parameters
    fs = 10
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

    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

    ax.scatter(event_barycenters[:,0], event_barycenters[:,1], 
               c='k', marker='*', s=4**2,
               )

    cmap = plt.get_cmap('magma')
    norm = mpl.colors.Normalize(vmin=wmin,vmax=wmax)

    ax.scatter(
        vertices[:, 0], vertices[:, 1], 
        c=cmap(norm(weights)), zorder=10,
    )
    ax.triplot(
        vertices[:, 0], vertices[:, 1], d.simplices,
        color="gray", ls="-",alpha=0.9,
    )

    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xmin=corners[:,0].min(), xmax=corners[:,0].max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ymin=corners[:,1].min(), ymax=corners[:,1].max())
    ax.set_title(title)
    ax.set_box_aspect(1)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, 
                        cmap=cmap, norm=norm, 
                        fraction=0.086, pad=0.04, aspect=10,
                        )
    cbar.set_label(r'weight')
    cbar.ax.tick_params(labelsize=0.8*fs)

    #plt.savefig(outfile, bbox_inches='tight', dpi=1200)
    plt.savefig(outfile.replace('png','pdf'), format='pdf', bbox_inches='tight')
    return fig



def plot_diagnostics(backend, nburn, wmin, wmax, outfile):
    """
    """

    chains = backend.get_chain()
    nsteps = len(chains['tri'])
    ntemps = backend.ntemps
    nwalkers = backend.nwalkers
    backend_nleaves = backend.get_nleaves()

    #####################################
    # Plotting parameters
    fs = 10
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

    ## Acceptance fractions ##
    for t in range(ntemps):
        fig, ax = plt.subplots(1, 1, figsize=(6,6))
        xticks = np.arange(nwalkers)+1
        for move in backend.get_move_info():
            acceptance_frac = backend.get_move_info()[move]['acceptance_fraction'][t]
            if 'RJ' in move:
                ax.scatter(xticks, 100*acceptance_frac,
                           s=7**2, edgecolor='k', facecolor='white',
                           )
            else:
                ax.scatter(xticks, 100*acceptance_frac, 
                           s=7**2,
                           )
        ax.scatter([], [], s=7**2, edgecolor='k', facecolor='white', label=r'rj move')
        ax.scatter([], [], s=7**2, edgecolor='k', facecolor='k', label=r'moves')
        ax.set_xlabel(r'walkers')
        ax.set_xticks(xticks)
        ax.set_ylabel(r'Acceptance fraction')
        ax.legend(loc='best')
        ax.set_box_aspect(1)
        filename = '/'.join(outfile.split('/')[:-1])+'/AcceptanceFraction_temp%i'%t+outfile.split('/')[-1]
        #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    ## Log-likelihood convergence ##
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    for w in range(nwalkers):
        ax.plot(backend.get_log_like()[nburn:nsteps, 0, w], 
                #label=w,
                )
    ax.set_xlabel(r'Iterations')
    ax.set_ylabel(r'Log-likelihood')
    #ax.legend(loc='best')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/LogLikeConvergence'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)


    ## Posterior checks ##
    # Number of vertices
    bins = np.linspace(0, backend.nleaves_max['tri'])
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    for t in range(ntemps):
        nvertices = backend_nleaves['tri'][:,t,:].ravel()
        hist, _ = np.histogram(nvertices, bins=bins)
        ax.stairs(hist, bins, label='temp %i' %t)
    #ax.axvline(x=backend.nleaves_min['tri'], color='gray', linestyle='--')
    ax.axvline(x=backend.nleaves_max['tri'], color='gray', linestyle='--')
    ax.set_xlabel(r'Number of vertices')
    ax.set_ylabel(r'N')
    ax.legend(loc='best')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/Nvertices'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    # Corner weights
    bins = np.linspace(wmin,wmax,wmax-wmin+1)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    for t in range(ntemps):
        corner_weights = np.array([chains["corner_w"][step, t, walker]
                                   for step, walker in product(range(nburn,nsteps), range(nwalkers))
                                   ]).ravel()
        hist, _ = np.histogram(corner_weights, bins=bins)
        ax.stairs(hist, bins, label='temp %i' %t)
    ax.axvline(x=wmin, color='gray', linestyle='--')
    ax.axvline(x=wmax, color='gray', linestyle='--')
    ax.set_xlabel(r'Corner weights')
    ax.set_ylabel(r'N')
    ax.legend(loc='best')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/CornerWeights'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    # Vertices weights
    inds = backend.get_inds()
    bins = np.linspace(wmin,wmax,wmax-wmin+1)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    for t in range(ntemps):
        vertice_weights = np.concatenate([chains["tri"][step, t, walker][inds["tri"][step, t, walker]][:,-1]
                                   for step, walker in product(range(nburn,nsteps), range(nwalkers))
                                   ])
        hist, _ = np.histogram(vertice_weights, bins=bins)
        ax.stairs(hist, bins, label='temp %i' %t)
    ax.axvline(x=wmin, color='gray', linestyle='--')
    ax.axvline(x=wmax, color='gray', linestyle='--')
    ax.set_xlabel(r'Vertices weights')
    ax.set_ylabel(r'N')
    ax.legend(loc='best')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/VerticesWeights'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)



def plot_maps(d2N_inferred, xgrid, ygrid,
              outfile):
    """
    """

    #####################################
    # Plotting parameters
    fs = 10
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

    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]

    ## Compute `astro' map
    params = params_mock_pop()
    m1g = np.linspace(params['m1_low']+0.01, params['m1_high'], 101)
    pdfs_m1 = utils.p_m1(m1g,
                       params['alpha_1'], params['alpha_2'], params['m_break'], params['m1_low'], params['m1_high'],
                       params['mu_1'], params['sigma_1'],
                       params['mu_2'], params['sigma_2'],
                       params['lamda_0'], params['lamda_1'],
                       params['delta_m1'], norm=False,
                      )
    pdfs_m1 /= np.trapezoid(x=m1g, y=pdfs_m1)

    ## Mass ratio distribution
    qg = np.linspace(0,1,100)
    pdfs_q_m1 = np.array([
        pdf_q_m1(qg, m1, params['betaq'], params['m1_low'])
        for m1 in m1g
    ])
    pdfs_q = np.trapezoid(x=m1g, y=pdfs_q_m1*pdfs_m1[:,None], axis=0)
    pdfs_q /= np.trapezoid(x=qg, y=pdfs_q)
    d2n_astro = pdfs_m1[:,None] * pdfs_q_m1

    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    #print(d2n_astro.min(), d2n_astro.max())
    cmap = plt.get_cmap('viridis')
    norm = mpl.colors.Normalize(vmin=-20,vmax=0)
    c = ax.pcolormesh(m1g, qg, np.log(d2n_astro).T,
                      cmap=cmap,
                      norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'ln(pdf)')
    cbar.set_ticks(np.linspace(-20,0,5))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(m1_grid.min(), m1_grid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(q_grid.min(), q_grid.max())
    ax.set_title(r"Mock population")
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/logn_astro'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log number of events ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(np.log(d2N_inferred), 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=-20,vmax=5)
    c = ax.pcolormesh(xgrid, ygrid, median,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'Median d2N/dxdy')
    #cbar.set_ticks(np.linspace(-20,5,6))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(m1_grid.min(), m1_grid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(q_grid.min(), q_grid.max())
    ax.set_title(r'Inferred population')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/median_logN'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log pdf ##
    estimated_num_events = np.sum(d2N_inferred, axis=(1,2)) *dx *dy
    d2n_inferred = d2N_inferred /estimated_num_events[:,None,None]
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(np.log(d2n_inferred), 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    norm = mpl.colors.Normalize(vmin=-20,vmax=0)
    c = ax.pcolormesh(xgrid, ygrid, median,
                      cmap=cmap,
                      norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'Median ln(pdf)')
    cbar.set_ticks(np.linspace(-20,0,5))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(m1_grid.min(), m1_grid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(q_grid.min(), q_grid.max())
    ax.set_title(r'Inferred population')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/median_logn'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Uncertainty in log number of events ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    low = np.quantile(np.log(d2n_inferred), 0.05, axis=0)
    high = np.quantile(np.log(d2n_inferred), 0.95, axis=0)
    diff = high - low
    #print(diff.min(), diff.max())
    cmap = plt.get_cmap('magma')
    #norm = mpl.colors.LogNorm(vmin=1,vmax=5e1)
    c = ax.pcolormesh(xgrid, ygrid, diff,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'$95\%-5\%$ CI on ln(pdf)')
    #cbar.set_ticks(np.logspace(0,1,2))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(m1_grid.min(), m1_grid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(q_grid.min(), q_grid.max())
    ax.set_title(r'Uncertainty')
    ax.set_box_aspect(1)
    filename = '/'.join(outfile.split('/')[:-1])+'/error_logN'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')



def plot_Nevents(d2N_inferred, xgrid, ygrid, 
                 Nevents, outfile):
    """
    """
    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    estimated_num_events = np.sum(d2N_inferred, axis=(1,2)) *dx *dy

    #####################################
    # Plotting parameters
    fs = 10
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

    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    bins = np.logspace(0,6,50)
    hist, _ = np.histogram(estimated_num_events, bins=bins)
    ax.stairs(hist, bins)
    ax.axvline(Nevents, color='r')

    ax.set_xlabel('Estimated number of events')
    ax.set_xscale('log')
    ax.set_ylabel('N')
    ax.set_box_aspect(1)

    filename = '/'.join(outfile.split('/')[:-1])+'/Nevents'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)



def plot_marginals(d2N_inferred, xgrid, ygrid,
                   events, Nsamples,
                   priors, Nevents, outfile):
    """
    """
    num_events = int(len(events) /num_samples)

    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    # marginal distributions
    log_dNdx_inf = np.log(np.sum(d2N_inferred, axis=1) *dy)
    log_dNdy_inf = np.log(np.sum(d2N_inferred, axis=2) *dx)
    inferred_rates = [log_dNdx_inf, log_dNdy_inf]

    ## Prior rate ##
    """
    print('Computing prior rates over a grid...')
    d2N_prior = np.zeros((len(priors), ygrid.shape[0], xgrid.shape[0]))
    for ind in trange(len(priors)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(priors[ind])
        log_rate = this_delo.interpolate(grid).reshape(ygrid.shape[0], xgrid.shape[0])
        d2N_prior[ind] = np.exp(log_rate)
    # marginal distributions
    log_dNdx_prior = np.log(np.sum(d2N_prior, axis=1) *dy)
    log_dNdy_prior = np.log(np.sum(d2N_prior, axis=2) *dx)
    prior_rates = [log_dNdx_prior, log_dNdy_prior]
    """

    ## Compute `astro' marginals
    params = params_mock_pop()
    m1g = np.linspace(params['m1_low']+0.01, params['m1_high'], 1001)
    pdfs_m1 = utils.p_m1(m1g,
                       params['alpha_1'], params['alpha_2'], params['m_break'], params['m1_low'], params['m1_high'],
                       params['mu_1'], params['sigma_1'],
                       params['mu_2'], params['sigma_2'],
                       params['lamda_0'], params['lamda_1'],
                       params['delta_m1'], norm=False,
                      )
    pdfs_m1 /= np.trapezoid(x=m1g, y=pdfs_m1)

    ## Mass ratio distribution
    qg = np.linspace(0,1,1000)
    pdfs_q_m1 = np.array([
        pdf_q_m1(qg, m1, params['betaq'], params['m1_low'])
        for m1 in m1g
    ])
    pdfs_q = np.trapezoid(x=m1g, y=pdfs_q_m1*pdfs_m1[:,None], axis=0)
    pdfs_q /= np.trapezoid(x=qg, y=pdfs_q)

    astro_grids = [m1g, qg]
    astro_rates = [np.log(Nevents *pdfs_m1), np.log(Nevents *pdfs_q)]


    # Plotting parameters
    fs = 10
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


    x_labels = [r'$m_1\ [\mathrm{M}_\odot]$', r'$q$']
    grids = [xgrid, ygrid]
    y_labels = [r'$\mathrm{ln}(\mathrm{dN}/\mathrm{d}x)$',
                r'$\mathrm{ln}(\mathrm{dN}/\mathrm{d}y)$'
                ]
    ymins = [-5, 5]
    ymaxs = [10, 13]
    for n in range(2):

        fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

        ax.plot(astro_grids[n], astro_rates[n],
                color="black", ls="--",
                label=r"`Astro' pop",
                )

        low_inf = np.quantile(inferred_rates[n], 0.05, axis=0)
        median_inf = np.quantile(inferred_rates[n], 0.5, axis=0)
        high_inf = np.quantile(inferred_rates[n], 0.95, axis=0)
        ax.plot(grids[n], median_inf, color="firebrick")
        ax.fill_between(grids[n], low_inf, high_inf,
                        color="firebrick", alpha=0.5,
                        label='Inferred',
                        )

        ## Events PE samples ##
        selected_events = np.random.choice(num_events, size=100, replace=False)
        for k in selected_events:
            kde_eventk = gaussian_kde(events[k*num_samples:(k+1)*num_samples,n])
            if n==0:
                ax.plot(grids[n], np.log(kde_eventk(grids[n])),
                        color='gray', alpha=0.1,
                       )
            elif n==1:
                ax.plot(grids[n], np.log(kde_eventk(grids[n])),
                        color='gray', alpha=0.1,
                       )

        ax.plot([],[],
                color='gray', alpha=0.5,
                label=r'PE samples',
               )

        #low_prior = np.quantile(prior_rates[n], 0.05, axis=0)
        #median_prior = np.quantile(prior_rates[n], 0.5, axis=0)
        #high_prior = np.quantile(prior_rates[n], 0.95, axis=0)
        #ax.plot(grids[n], median_prior, color="forestgreen", alpha=0.5)
        #ax.fill_between(grids[n], low_prior, high_prior,
        #                color="forestgreen", alpha=0.2,
        #                label='Prior',
        #                )

        ax.set_xlabel(x_labels[n])
        ax.set_xlim(xmin=grids[n].min(),xmax=grids[n].max())
        ax.set_ylabel(y_labels[n])
        ax.set_ylim(ymin=ymins[n], ymax=ymaxs[n])
        if n==0:
            ax.legend(loc='upper right')
        ax.set_box_aspect(1)

        filename = '/'.join(outfile.split('/')[:-1])+'/dNd%s'%(['m1','q'][n])+outfile.split('/')[-1]
        #plt.savefig(filename, bbox_inches='tight', dpi=1200)
        plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


def plot_marginals_pdf(d2N_inferred, xgrid, ygrid, 
                   events, Nsamples,
                   priors, outfile):
    """
    """
    num_events = int(len(events) /num_samples)

    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    # marginal distributions
    estimated_num_events = np.sum(d2N_inferred, axis=(1,2)) *dx *dy
    d2n_inferred = d2N_inferred /estimated_num_events[:,None,None]
    log_dndx_inf = np.log(np.sum(d2n_inferred, axis=1) *dy)
    log_dndy_inf = np.log(np.sum(d2n_inferred, axis=2) *dx)
    inferred_rates = [log_dndx_inf, log_dndy_inf]

    ## Prior rate ##
    """
    print('Computing prior rates over a grid...')
    d2N_prior = np.zeros((len(priors), ygrid.shape[0], xgrid.shape[0]))
    for ind in trange(len(priors)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(priors[ind])
        log_rate = this_delo.interpolate(grid).reshape(ygrid.shape[0], xgrid.shape[0])
        d2N_prior[ind] = np.exp(log_rate)
    # marginal distributions
    estimated_num_events_prior = np.sum(d2N_prior, axis=(1,2)) *dx *dy
    d2n_prior = d2N_prior /estimated_num_events_prior[:,None,None]
    log_dndx_prior = np.log(np.sum(d2n_prior, axis=1) *dy)
    log_dndy_prior = np.log(np.sum(d2n_prior, axis=2) *dx)
    prior_rates = [log_dndx_prior, log_dndy_prior]
    """

    ## Compute `astro' marginals
    params = params_mock_pop()
    m1g = np.linspace(params['m1_low']+0.01, params['m1_high'], 1001)
    pdfs_m1 = utils.p_m1(m1g,
                       params['alpha_1'], params['alpha_2'], params['m_break'], params['m1_low'], params['m1_high'],
                       params['mu_1'], params['sigma_1'],
                       params['mu_2'], params['sigma_2'],
                       params['lamda_0'], params['lamda_1'],
                       params['delta_m1'], norm=False,
                      )
    pdfs_m1 /= np.trapezoid(x=m1g, y=pdfs_m1)

    ## Mass ratio distribution
    qg = np.linspace(0,1,1000)
    pdfs_q_m1 = np.array([
        pdf_q_m1(qg, m1, params['betaq'], params['m1_low'])
        for m1 in m1g
    ])
    pdfs_q = np.trapezoid(x=m1g, y=pdfs_q_m1*pdfs_m1[:,None], axis=0)
    pdfs_q /= np.trapezoid(x=qg, y=pdfs_q)
    d2n_astro = pdfs_m1[:,None] * pdfs_q_m1

    astro_grids = [m1g, qg]
    astro_rates = [np.log(pdfs_m1), np.log(pdfs_q)]


    #####################################
    # Plotting parameters
    fs = 10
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


    x_labels = [r'$m_1\ [\mathrm{M}_\odot]$', r'$q$']
    grids = [xgrid, ygrid]
    y_labels = [r'$\mathrm{ln}(\mathrm{dN}/\mathrm{d}[m_1/\mathrm{M}_\odot])$',
                r'$\mathrm{ln}(\mathrm{dN}/\mathrm{d}q)$'
                ]
    ymins = [-10, -2]
    ymaxs = [0, 2]
    for n in range(2):

        fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

        ax.plot(astro_grids[n], astro_rates[n], 
                color="black", ls="--",
                label=r"`Astro' pop",
                )

        low_inf = np.quantile(inferred_rates[n], 0.05, axis=0)
        median_inf = np.quantile(inferred_rates[n], 0.5, axis=0)
        high_inf = np.quantile(inferred_rates[n], 0.95, axis=0)
        ax.plot(grids[n], median_inf, color="firebrick")
        ax.fill_between(grids[n], low_inf, high_inf, 
                        color="firebrick", alpha=0.5,
                        label='Inferred',
                        )
        ## Events PE samples ##
        selected_events = np.random.choice(num_events, size=100, replace=False)
        for k in selected_events:
            kde_eventk = gaussian_kde(events[k*num_samples:(k+1)*num_samples,n])
            if n==0:
                ax.plot(grids[n], np.log(5e-3*kde_eventk(grids[n])),
                        color='gray', alpha=0.1,
                       )
            elif n==1:
                ax.plot(grids[n], np.log(1e-1*kde_eventk(grids[n])),
                        color='gray', alpha=0.1,
                       )

        ax.plot([],[],
                color='gray', alpha=0.5,
                label=r'PE samples',
               )

        #low_prior = np.quantile(prior_rates[n], 0.05, axis=0)
        #median_prior = np.quantile(prior_rates[n], 0.5, axis=0)
        #high_prior = np.quantile(prior_rates[n], 0.95, axis=0)
        #ax.plot(grids[n], median_prior, color="forestgreen", alpha=0.5)
        #ax.fill_between(grids[n], low_prior, high_prior,
        #                color="forestgreen", alpha=0.2,
        #                label='Prior',
        #                )

        ax.set_xlabel(x_labels[n])
        ax.set_xlim(xmin=grids[n].min(),xmax=grids[n].max())
        ax.set_ylabel(y_labels[n])
        ax.set_ylim(ymin=ymins[n], ymax=ymaxs[n])
        if n==0:
            ax.legend(loc='upper right')
        ax.set_box_aspect(1)

        filename = '/'.join(outfile.split('/')[:-1])+'/dnd%s'%(['m1','q'][n])+outfile.split('/')[-1]
        #plt.savefig(filename, bbox_inches='tight', dpi=1200)
        plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


def plot_KL_divergence(d2N_inferred, xgrid, ygrid,
                       outfile):
    """
    """
    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    estimated_num_events = np.sum(d2N_inferred, axis=(1,2)) *dx *dy
    d2n_inferred = d2N_inferred /estimated_num_events[:,None,None]

    ## Compute `astro' map
    params = params_mock_pop()
    pdfs_m1 = utils.p_m1(xgrid,
                       params['alpha_1'], params['alpha_2'], params['m_break'], params['m1_low'], params['m1_high'],
                       params['mu_1'], params['sigma_1'],
                       params['mu_2'], params['sigma_2'],
                       params['lamda_0'], params['lamda_1'],
                       params['delta_m1'], norm=False,
                      )
    pdfs_m1 /= np.trapezoid(x=xgrid, y=pdfs_m1)

    ## Mass ratio distribution
    pdfs_q_m1 = np.array([
        pdf_q_m1(ygrid, m1, params['betaq'], params['m1_low'])
        for m1 in xgrid
    ])
    d2n_astro = pdfs_m1[:,None] * pdfs_q_m1


    kl_divs = np.zeros((ygrid.shape[0],xgrid.shape[0]))
    for i,j in product(range(ygrid.shape[0]),range(xgrid.shape[0])):
        kl_divs[i,j] = kl_divergence_kde_p_known_q(
                d2n_inferred[:,i,j], 
                d2n_astro[j,i],
                )

    #####################################
    # Plotting parameters
    fs = 10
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

    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    #print(kl_divs.min(), kl_divs.max())
    cmap = plt.get_cmap('magma')
    #norm = mpl.colors.LogNorm(vmin=1,vmax=5e1)
    c = ax.pcolormesh(xgrid, ygrid, kl_divs,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")

    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'KL divergence with astro pop')
    #cbar.set_ticks(np.linspace(0,20,5))
    #cbar.set_ticks(np.logspace(0,1,2))
    cbar.ax.tick_params(labelsize=0.8*fs)

    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r' ')
    ax.set_box_aspect(1)

    filename = '/'.join(outfile.split('/')[:-1])+'/KL_div'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


##################################################################
### Run it!
###
##################################################################
if __name__ == "__main__":

    work_dir = './'
    data_dir = os.path.join(work_dir,'data')
    outdir_dir = os.path.join(work_dir,'results')
    plot_dir = os.path.join(work_dir,'plots')

    # Define command line options
    parser = argparse.ArgumentParser()
    # Random seed for mock population
    parser.add_argument("--seed", dest='seed', help="Random seed that was used to generate the mock gw events", type=int, default=1)
    # Number of events in mock population
    parser.add_argument("--events", dest='events', help="Number of events in the mock population", type=int, default=512)
    # Initial Delaunay
    parser.add_argument("--start", dest='Nstart', help="Number of vertices in initial Delaunay", type=int, default=10)
    # Prior range
    parser.add_argument("--m1min", dest='m1_min', help="Lower range of the primary mass distribution", type=float, default=3.0)
    parser.add_argument("--m1max", dest='m1_max', help="Upper range of the primary mass distribution", type=float, default=150.0)
    parser.add_argument("--qmin", dest='q_min', help="Lower range of the mass ratio distribution", type=float, default=0.0)
    parser.add_argument("--qmax", dest='q_max', help="Upper range of the mass ratio distribution", type=float, default=1.0)
    parser.add_argument("--wmin", dest='wmin', help="Lower range of the uniform distribution for the weights of vertices", type=int, default=-20)
    parser.add_argument("--wmax", dest='wmax', help="Upper range of the uniform distribution for the weights of vertices", type=int, default=15)
    # Number of triangulations to use for plots
    parser.add_argument("--triangles", dest='Ntri', help="Number of triangulations to use for plotting", type=int, default=1_000)
    # Number of triangulations to use for plots
    parser.add_argument("--burn", dest='nburn', help="Burn", type=int, default=500)
    # Show the plots
    parser.add_argument("-p", dest='show_plots', action='store_true', help="Show plots")
    args = parser.parse_args()
    nburn = args.nburn

    np.random.seed(args.seed)
    label = 'm1_q_%ievs_seed%i' %(args.events,args.seed)

    # READ data
    parameter_keys = ["m1", "z", "q"]
    outfile = '../datasets/samples_no_mass_gap_pop_%i_evs_3194_samples_sample_in_q_zmax_1.5_seed_%s.npz' %(args.events,args.seed)
    if os.path.exists(outfile):
        print('Loading samples from:', outfile)
        data_file = np.load(outfile)
        observed_events = np.vstack([data_file[key + "s"] for key in parameter_keys]).T
        event_logpriors = np.log(data_file["priors"])
        num_events = int(data_file["nevents"])
        num_samples = int(data_file["nsamples"])
        num_draws = int(data_file["ndraws"])
        print(
            f"Running with {num_events} events × {num_samples} samples = {num_events*num_samples} total samples"
        )
        barycenters = observed_events.reshape(num_events, num_samples, len(parameter_keys)).mean(axis=1)
    else:
        raise ValueError("File %s could not be found." %outfile)


    m1_min, m1_max, q_min, q_max = \
            args.m1_min, args.m1_max, args.q_min, args.q_max
    corners = np.array([
        [m1_min, q_min],
        [m1_min, q_max],
        [m1_max, q_min],
        [m1_max, q_max],
    ])


    # Some properties of the delaunay sampling scheme
    branch_names = ["tri", "corner_w", "kappa"]
    ndims = dict(zip(branch_names, [3, 4, 1]))
    nleaves_min = dict(zip(branch_names, [4, 1, 1]))
    nleaves_max = dict(zip(branch_names, [100, 1, 1]))

    # Set priors
    priors = set_priors(corners, w_min=args.wmin, w_max=args.wmax)


    # Load triangulations from prior
    filename = 'prior_triangulations.npy'
    outfile_prior = os.path.join(data_dir, filename)
    if os.path.exists(outfile_prior):
        print('Loading prior triangulations from', outfile_prior)
        triangulations_prior = np.load(outfile_prior, allow_pickle=True)
    else:
        raise ValueError('File %s could not be found.' %outfile_prior)

    """
    print('Generating random initial delaunay configuration...')
    le_log = -np.inf
    for _ in range(10_000):
        init_proposal = initial_delaunay_proposal(event_barycenters, corners, args.Nstart,
                                                  priors, ndims,
        )
        le_log = log_like_fn([init_proposal[key] for key in ["tri", "corner_w"]]) or -1e300
        if le_log > -1e300:
            break
    else:
        raise ValueError("Didn't work")

    # Plot initial delaunay
    outfile = os.path.join(plot_dir, 'InitialDelaunayProposal_events%i_samples%i.png')
    plot_delaunay(barycenters, init_proposal, corners, wmin=args.wmin, wmax=args.wmax,
                  title=r'Initial Delaunay Proposal', outfile=outfile,
                  )
    """

    # Get results from sampling
    backend_file = f"{label}/backend"
    if os.path.exists(backend_file):
        print('Loading sampling results from %s' %backend_file)
        with open(backend_file, "rb") as f:
            backend = pickle.load(f)
        last_sample = backend.get_last_sample()
    else:
        raise ValueError('File %s could not be found' %backend_file)

    chain = backend.get_chain()
    nsteps = len(chain['tri'])
    inds = backend.get_inds()
    triangulations =  [
            chain["tri"][step, 0, walker][inds["tri"][step, 0, walker]]
            for step, walker in product(range(nburn,nsteps), range(backend.nwalkers))
            ]
    print('Total number of triangulations after burning: %i' %(len(triangulations)))
    corner_weights = np.array([
        chain["corner_w"][step, 0, walker]
        for step, walker in product(range(nburn,nsteps), range(backend.nwalkers))
        ])
    triangulations = [
            np.vstack([triangulations[ind],np.c_[corners, corner_weights[ind].T]])
            for ind in range(len(triangulations))
            ]
    selected_tris = np.random.choice(len(triangulations), size=args.Ntri, replace=False)
    ## Estimated log-rates ##
    m1_grid = np.linspace(m1_min, m1_max, 148)
    q_grid = np.linspace(q_min, q_max, 101)
    X, Y = np.meshgrid(m1_grid, q_grid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dm1 = m1_grid[1] - m1_grid[0]
    dq = q_grid[1] - q_grid[0]
    d2N_inferred = np.zeros((len(selected_tris), q_grid.shape[0], m1_grid.shape[0]))
    print('Computing inferred rates over a grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(triangulations[tri_ind])
        log_rate = this_delo.interpolate(grid).reshape(q_grid.shape[0], m1_grid.shape[0])
        d2N_inferred[ind] = np.exp(log_rate)
        
    # Plot final delaunay of one walker
    temp = 0
    walker = -1
    final_proposal = {"tri":last_sample.branches["tri"].coords[temp, walker, last_sample.branches["tri"].inds[temp, walker]]
                      } | {
                        "corner_w": last_sample.branches["corner_w"].coords[temp, walker]
                        }

    #outfile = os.path.join(plot_dir, 'FinalDelaunayProposal_%i_evs_3194_samples_sample_in_q_zmax_1.5_seed_%i.png' %(args.events,args.seed))
    #plot_delaunay(barycenters[:,(0,2)], final_proposal, corners, wmin=args.wmin, wmax=args.wmax,
    #              title=r'Delaunay Proposal', outfile=outfile,
    #              )

    # Plot some diagnostics of the sampling
    outfile = os.path.join(plot_dir, '_%i_evs_3194_samples_seed_%i.png' %(args.events,args.seed))
    #plot_diagnostics(backend, nburn=nburn, wmin=args.wmin, wmax=args.wmax, outfile=outfile)

    # Plot the estimated number of events
    #plot_Nevents(d2N_inferred, m1_grid, q_grid, 
    #             Nevents=num_draws, outfile=outfile,
    #             )
    
    # Plot the reconstructed pdf
    plot_maps(d2N_inferred, m1_grid, q_grid,
              outfile=outfile,
              )

    # Plot the marginal distributions and compare with `astro' pop
    #plot_marginals(d2N_inferred, m1_grid, q_grid, 
    #               events=observed_events[:,(0,2)], Nsamples=num_samples,
    #               priors=triangulations_prior, 
    #               Nevents=num_draws, outfile=outfile)
    plot_marginals_pdf(d2N_inferred, m1_grid, q_grid,
                   events=observed_events[:,(0,2)], Nsamples=num_samples,
                   priors=triangulations_prior,
                   outfile=outfile)

    # Plot the KL divergence of inferred distribution with `astro' pop
    """
    m1_grid_coarse = np.linspace(m1_min, m1_max, 51)
    q_grid_coarse = np.linspace(q_min, q_max, 50)
    X, Y = np.meshgrid(m1_grid_coarse, q_grid_coarse)
    grid_coarse = np.c_[X.ravel(), Y.ravel()]
    d2N_inferred = np.zeros((len(selected_tris), q_grid_coarse.shape[0], m1_grid_coarse.shape[0]))
    print('Computing inferred rates over a coarsed grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(triangulations[tri_ind])
        log_rate = this_delo.interpolate(grid_coarse).reshape(q_grid_coarse.shape[0], m1_grid_coarse.shape[0])
        d2N_inferred[ind] = np.exp(log_rate)
    plot_KL_divergence(d2N_inferred, m1_grid_coarse, q_grid_coarse,
                       outfile=outfile)
    """

    if args.show_plots:
        plt.show()
