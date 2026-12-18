import numpy as np
import pickle
from itertools import product
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy import stats, special
from scipy.spatial import Delaunay
from scipy.stats import gaussian_kde
from local_utils import delaunaytor
from generate_events import generate_pop, p_det
from triangulate import set_uniform_priors, make_valid_delaunay
from likelihoods import TwoDDelaunay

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
               c='k', marker='*', s=7**2,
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

    ax.set_xlabel(r'x')
    ax.set_xlim(xmin=corners[:,0].min(), xmax=corners[:,0].max())
    ax.set_ylabel(r'y')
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
    estimated_num_events = np.sum(d2N_inferred, axis=(1,2)) *dx *dy
    d2n_inferred = d2N_inferred /estimated_num_events[:,None,None]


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

    ax.set_xlabel(r'x')
    ax.set_xlim(-10,10)
    ax.set_ylabel(r'y')
    ax.set_ylim(-10,10)
    ax.set_title(r'Inferred population')
    ax.set_box_aspect(1)

    filename = '/'.join(outfile.split('/')[:-1])+'/median_logN'+outfile.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log pdf ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(np.log(d2n_inferred), 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    norm = mpl.colors.Normalize(vmin=-20,vmax=-2)
    c = ax.pcolormesh(xgrid, ygrid, median,
                      cmap=cmap,
                      norm=norm,
                      )
    c.set_edgecolor("face")

    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'Median ln(pdf)')
    cbar.set_ticks(np.linspace(-20,-2,7))
    cbar.ax.tick_params(labelsize=0.8*fs)

    ax.set_xlabel(r'x')
    ax.set_xlim(-10,10)
    ax.set_ylabel(r'y')
    ax.set_ylim(-10,10)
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
    norm = mpl.colors.LogNorm(vmin=1,vmax=5e1)
    c = ax.pcolormesh(xgrid, ygrid, diff,
                      cmap=cmap,
                      norm=norm,
                      )
    c.set_edgecolor("face")

    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'$95\%-5\%$ CI on ln(pdf)')
    cbar.set_ticks(np.logspace(0,1,2))
    cbar.ax.tick_params(labelsize=0.8*fs)

    ax.set_xlabel(r'x')
    ax.set_xlim(-10,10)
    ax.set_ylabel(r'y')
    ax.set_ylim(-10,10)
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
                   astro_pop, priors, Nevents, outfile):
    """
    """
    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    # marginal distributions
    log_dNdx_inf = np.log(np.sum(d2N_inferred, axis=1) *dy)
    log_dNdy_inf = np.log(np.sum(d2N_inferred, axis=2) *dx)

    ## Prior rate ##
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

    ## Compute `astro' marginals
    pdf = astro_pop.pdf(grid)
    pdf = pdf.reshape(ygrid.shape[0], xgrid.shape[0])
    d2N_astro = pdf * Nevents
    log_dNdx_astro = np.log(np.sum(d2N_astro, axis=0) *dy)
    log_dNdy_astro = np.log(np.sum(d2N_astro, axis=1) *dx)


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


    x_labels = [r'$x$', r'$y$']
    grids = [xgrid,ygrid]
    y_labels = [r'$\mathrm{ln}(\mathrm{dN}/\mathrm{d}x)$',
                r'$\mathrm{ln}(\mathrm{dN}/\mathrm{d}y)$'
                ]
    astro_rates = [log_dNdx_astro, log_dNdy_astro]
    inferred_rates = [log_dNdx_inf, log_dNdy_inf]
    prior_rates = [log_dNdx_prior, log_dNdy_prior]
    for n in range(2):
        low_inf = np.quantile(inferred_rates[n], 0.05, axis=0)
        median_inf = np.quantile(inferred_rates[n], 0.5, axis=0)
        high_inf = np.quantile(inferred_rates[n], 0.95, axis=0)

        low_prior = np.quantile(prior_rates[n], 0.05, axis=0)
        median_prior = np.quantile(prior_rates[n], 0.5, axis=0)
        high_prior = np.quantile(prior_rates[n], 0.95, axis=0)

        fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

        ax.plot(grids[n], astro_rates[n], 
                color="black", ls="--",
                label=r"`Astro' pop",
                )

        ax.plot(grids[n], median_inf, color="firebrick")
        ax.fill_between(grids[n], low_inf, high_inf, 
                        color="firebrick", alpha=0.5,
                        label='Inferred',
                        )

        ax.plot(grids[n], median_prior, color="forestgreen", alpha=0.5)
        ax.fill_between(grids[n], low_prior, high_prior,
                        color="forestgreen", alpha=0.2,
                        label='Prior',
                        )

        ax.set_xlabel(x_labels[n])
        ax.set_xlim(xmin=grids[n].min(),xmax=grids[n].max())
        ax.set_ylabel(y_labels[n])
        ax.set_ylim(ymin=-20, ymax=10)
        if n==0:
            ax.legend(loc='lower center')
        ax.set_box_aspect(1)

        filename = '/'.join(outfile.split('/')[:-1])+'/dNd%s'%(['x','y'][n])+outfile.split('/')[-1]
        #plt.savefig(filename, bbox_inches='tight', dpi=1200)
        plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


def plot_KL_divergence(d2N_inferred, xgrid, ygrid,
                       astro_pop, Nevents, outfile):
    """
    """
    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]

    ## `astro' pop
    d2N_astro = lambda x: Nevents*astro_pop.pdf(x)

    kl_divs = np.zeros((ygrid.shape[0],xgrid.shape[0]))
    for i,j in product(range(ygrid.shape[0]),range(xgrid.shape[0])):
        kl_divs[i,j] = kl_divergence_kde_p_known_q(
                d2N_inferred[:,i,j], 
                d2N_astro((xgrid[j],ygrid[i])),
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

    ax.set_xlabel(r'x')
    ax.set_xlim(-10,10)
    ax.set_ylabel(r'y')
    ax.set_ylim(-10,10)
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
    outdir_dir = os.path.join(work_dir,'results/injections_fullbox_wmin-40')
    plot_dir = os.path.join(work_dir,'plots')

    # Define command line options
    parser = argparse.ArgumentParser()
    # Set 'astro' population
    parser.add_argument("--mu1", dest='mu1', help="Mean of first distribution", default=np.array([-5,0]))
    parser.add_argument("--cov1", dest='cov1', help="Covariance matrix of first distribution",
                        default=np.array([[3,1],[1,3]]),
                        )
    parser.add_argument("--mu2", dest='mu2', help="Mean of second distribution", default=np.array([5,0]))
    parser.add_argument("--cov2", dest='cov2', help="Covariance matrix of second distribution",
                        default=np.array([[2,-1],[-1,1]]),
                        )
    # Set detection probability
    parser.add_argument("--sigma", dest='sigma_det', help="Exponential parameter of the detection probability", type=float, default=3)
    # Events and samples
    parser.add_argument("--events", dest='Nevents', help="Number of events", type=int, default=1_000)
    parser.add_argument("--samples", dest='Nsamples', help="Number of samples per event", type=int, default=3_000)
    # Injections
    parser.add_argument("--injections", dest='Ninjections', help="Number of injections", type=int, default=1_000_000)
    # Initial Delaunay
    parser.add_argument("--start", dest='Nstart', help="Number of vertices in initial Delaunay", type=int, default=6)
    # Prior range
    parser.add_argument("--wmin", dest='wmin', help="Lower range of the uniform distribution for the weights of vertices", type=int, default=-40)
    parser.add_argument("--wmax", dest='wmax', help="Upper range of the uniform distribution for the weights of vertices", type=int, default=10)
    # Number of triangulations to use for plots
    parser.add_argument("--triangles", dest='Ntri', help="Number of triangulations to use for plotting", type=int, default=1_000)
    # Number of triangulations to use for plots
    parser.add_argument("--burn", dest='nburn', help="Burn", type=int, default=500)
    # Random seed
    parser.add_argument("--seed", dest='seed', help="Random seed", type=int, default=42)
    # Show the plots
    parser.add_argument("-p", dest='show_plots', action='store_true', help="Show plots")
    args = parser.parse_args()
    nburn = args.nburn

    np.random.seed(args.seed)

    # READ data and injections
    filename = 'samples.txt'
    outfile = os.path.join(data_dir,filename)
    if os.path.exists(outfile):
        print('Loading samples from:', outfile)
        samples = np.loadtxt(outfile)
        Nevents_det = int(len(samples)/args.Nsamples)
        print('Number of detected events:', Nevents_det)
    else:
        raise ValueError("File %s could not be found." %outfile)
    event_logpriors = np.ones(samples.shape[0])
    event_limits = np.arange(0,len(samples),args.Nsamples)
    event_barycenters = (
        np.add.reduceat(samples, event_limits, axis=0) /args.Nsamples
    )

    filename = 'detected_injections.txt'
    outfile = os.path.join(data_dir,filename)
    if os.path.exists(outfile):
        print('Loading injections from:', outfile)
        with open(outfile,'r') as f:
            header = f.readline()
        Ninjections = int(header.split(': ')[-1].split('\n')[0])
        detected_injections = np.loadtxt(outfile, usecols=(0,1))
        injection_priors = np.loadtxt(outfile, usecols=2)
        injection_logpriors = np.log(injection_priors)
    else:
        raise ValueError("File %s could not be found." %outfile)

    xmin, xmax, ymin, ymax = -10, 10, -10, 10
    corners = np.array([
        [xmin,ymin],
        [xmin,ymax],
        [xmax,ymin],
        [xmax,ymax]
    ])
    if samples.max()>corners.max() or samples.min()<corners.min():
        #raise ValueError('Some samples are outside the box.')
        print('WARNING: Some samples are outside the box.')

    # Set likelihood
    log_like_fn = TwoDDelaunay(
            events=samples,
            events_log_prior=event_logpriors,
            num_events=len(samples)//args.Nsamples,
            num_samples=args.Nsamples,
            detected_injections=detected_injections,
            detected_injections_log_prior=injection_logpriors,
            num_injections=Ninjections,
            corners=corners,
            )

    # Some properties of the delaunay sampling scheme
    branch_names = ["tri", "corner_w"]
    ndims = dict(zip(branch_names, [3, 4]))
    nleaves_min = dict(zip(branch_names, [4, 1]))
    nleaves_max = dict(zip(branch_names, [100, 1]))

    # Set priors
    priors = set_uniform_priors(corners, w_min=args.wmin, w_max=args.wmax)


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
    """

    # Plot initial delaunay
    #outfile = os.path.join(plot_dir, 'InitialDelaunayProposal_events%i_samples%i.png' %(args.Nevents,args.Nsamples))
    #plot_delaunay(event_barycenters, init_proposal, corners, wmin=args.wmin, wmax=args.wmax,
    #              title=r'Initial Delaunay Proposal', outfile=outfile,
    #              )

    # Get results from sampling
    filename = 'backend_events%i_samples%i' %(args.Nevents,args.Nsamples)
    backend_file = os.path.join(outdir_dir, filename)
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
    xgrid = np.linspace(xmin,xmax,201)
    ygrid = np.linspace(ymin,ymax,200)
    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    d2N_inferred = np.zeros((len(selected_tris), ygrid.shape[0], xgrid.shape[0]))
    print('Computing inferred rates over a grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(triangulations[tri_ind])
        log_rate = this_delo.interpolate(grid).reshape(ygrid.shape[0], xgrid.shape[0])
        d2N_inferred[ind] = np.exp(log_rate)
        
    # Plot final delaunay of one walker
    temp = 0
    walker = -1
    final_proposal = {"tri":last_sample.branches["tri"].coords[temp, walker, last_sample.branches["tri"].inds[temp, walker]]
                      } | {
                        "corner_w": last_sample.branches["corner_w"].coords[temp, walker]
                        }

    outfile = os.path.join(plot_dir, 'FinalDelaunayProposal_temp%i_walker%i_events%i_samples%i.png' %(temp,walker,args.Nevents,args.Nsamples))
    #plot_delaunay(event_barycenters, final_proposal, corners, wmin=args.wmin, wmax=args.wmax,
    #              title=r'Delaunay Proposal', outfile=outfile,
    #              )

    # Plot some diagnostics of the sampling
    outfile = os.path.join(plot_dir, '_events%i_samples%i.png' %(args.Nevents,args.Nsamples))
    plot_diagnostics(backend, nburn=nburn, wmin=args.wmin, wmax=args.wmax, outfile=outfile)

    # Plot the estimated number of events
    plot_Nevents(d2N_inferred, xgrid, ygrid, 
                 Nevents=args.Nevents, outfile=outfile,
                 )
    
    # Plot the reconstructed pdf
    plot_maps(d2N_inferred, xgrid, ygrid,
              outfile=outfile,
              )

    # Plot the marginal distributions and compare with `astro' pop
    astro_pop = generate_pop(args.mu1,args.cov1,args.mu2,args.cov2)
    plot_marginals(d2N_inferred, xgrid, ygrid, 
                   astro_pop=astro_pop, priors=triangulations_prior, 
                   Nevents=args.Nevents, outfile=outfile)

    # Plot the KL divergence of inferred distribution with `astro' pop
    """
    xgrid_coarse = np.linspace(xmin,xmax,51)
    ygrid_coarse = np.linspace(ymin,ymax,50)
    X, Y = np.meshgrid(xgrid_coarse, ygrid_coarse)
    grid_coarse = np.c_[X.ravel(), Y.ravel()]
    d2N_inferred = np.zeros((len(selected_tris), ygrid_coarse.shape[0], xgrid_coarse.shape[0]))
    print('Computing inferred rates over a coarsed grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(triangulations[tri_ind])
        log_rate = this_delo.interpolate(grid_coarse).reshape(ygrid_coarse.shape[0], xgrid_coarse.shape[0])
        d2N_inferred[ind] = np.exp(log_rate)
    plot_KL_divergence(d2N_inferred, xgrid_coarse, ygrid_coarse,
                       astro_pop=astro_pop, 
                       Nevents=args.Nevents, outfile=outfile)
    """

    if args.show_plots:
        plt.show()
