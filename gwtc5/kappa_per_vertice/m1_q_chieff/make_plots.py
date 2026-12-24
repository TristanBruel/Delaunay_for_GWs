import numpy as np
import pickle
from itertools import product
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

from scipy import stats, special
from scipy.spatial import Delaunay
from scipy.stats import gaussian_kde
from scipy.interpolate import InterpolatedUnivariateSpline as spline
from local_utils import delaunaytor
from popsummary.popresult import PopulationResult
from run import set_priors, make_valid_delaunay
from astropy.cosmology import Planck15
from astropy import units as u

import os
import argparse
from tqdm import trange, tqdm
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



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



def plot_delaunay(event_barycenters, delaunay_proposal, corners, 
                  wmin, wmax,
                  title, plot_filename,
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

    #plt.savefig(plot_filename, bbox_inches='tight', dpi=1200)
    plt.savefig(plot_filename.replace('png','pdf'), format='pdf', bbox_inches='tight')
    return fig



def plot_diagnostics(backend, nburn, 
                     wmin, wmax, 
                     kmin, kmax, 
                     plot_filename):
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
        filename = '/'.join(plot_filename.split('/')[:-1])+'/AcceptanceFraction_temp%i'%t+plot_filename.split('/')[-1]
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
    filename = '/'.join(plot_filename.split('/')[:-1])+'/LogLikeConvergence'+plot_filename.split('/')[-1]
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
    filename = '/'.join(plot_filename.split('/')[:-1])+'/Nvertices'+plot_filename.split('/')[-1]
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
    filename = '/'.join(plot_filename.split('/')[:-1])+'/CornerWeights'+plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)

    # Vertices weights
    inds = backend.get_inds()
    bins = np.linspace(wmin,wmax,wmax-wmin+1)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    for t in range(ntemps):
        vertice_weights = np.concatenate([chains["tri"][step, t, walker][inds["tri"][step, t, walker]][:,-2]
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
    filename = '/'.join(plot_filename.split('/')[:-1])+'/VerticesWeights'+plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)


    # Vertices kappas
    inds = backend.get_inds()
    bins = np.linspace(kmin,kmax,kmax-kmin+1)
    fig, ax = plt.subplots(1, 1, figsize=(6,6))
    for t in range(ntemps):
        vertice_weights = np.concatenate([chains["tri"][step, t, walker][inds["tri"][step, t, walker]][:,-1]
                                   for step, walker in product(range(nburn,nsteps), range(nwalkers))
                                   ])
        hist, _ = np.histogram(vertice_weights, bins=bins)
        ax.stairs(hist, bins, label='temp %i' %t)
    ax.axvline(x=kmin, color='gray', linestyle='--')
    ax.axvline(x=kmax, color='gray', linestyle='--')
    ax.set_xlabel(r'Vertices kappas')
    ax.set_ylabel(r'N')
    ax.legend(loc='best')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/VerticesKappas'+plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)



def plot_maps_m1q(log_d2N_inferred, kappas_inferred, 
                  zeval, chieff_eval,
                  xgrid, ygrid,
                  plot_filename):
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


    ## Median log number of events ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(log_d2N_inferred, 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=-20,vmax=5)
    c = ax.pcolormesh(xgrid, ygrid, median,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'Median log(d2N/dm1dq)')
    #cbar.set_ticks(np.linspace(-20,5,6))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'$\Delta(m_1,q,\chi_\mathrm{eff})\times\Delta(\kappa)$')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/median_logN_m1q_%.1fchieff' %chieff_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log pdf ##
    estimated_num_events = np.sum(np.exp(log_d2N_inferred), axis=(1,2)) *dx *dy
    log_d2n_inferred = log_d2N_inferred -np.log(estimated_num_events[:,None,None])
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(log_d2n_inferred, 0.5, axis=0)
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
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'$\Delta(m_1,q,\chi_\mathrm{eff})\times\Delta(\kappa)$')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/median_logn_m1q_%.1fchieff' %chieff_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log rate ##
    toRate_at_zeval = np.exp([
        z_log_pdf(zeval, kap)
        for kap in kappas_inferred
        ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)
    log_rate = log_d2N_inferred +np.log(toRate_at_zeval)

    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(log_rate, 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=-20,vmax=5)
    c = ax.pcolormesh(xgrid, ygrid, median,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    #cbar.set_label(r'Median ln($\mathrm{d}^2\mathcal{R}/\mathrm{d}m_1\mathrm{d}q\ \times 1\mathrm{M}_\odot.\mathrm{Gpc}^{3}.\mathrm{yr})$' + '\nat $z=%.1f$' %zeval)
    cbar.set_label(r'Median log-rate at $z=%.1f,\chi_\mathrm{eff}=%.1f$' %(zeval,chieff_eval))
    #cbar.set_ticks(np.linspace(-20,5,6))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'$\Delta(m_1,q,\chi_\mathrm{eff})\times\Delta(\kappa)$')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/median_logR_m1q_%.1fchieff' %chieff_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Uncertainty in log density of events ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    low = np.quantile(log_d2n_inferred, 0.05, axis=0)
    high = np.quantile(log_d2n_inferred, 0.95, axis=0)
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
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'Uncertainty')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/error_logn_m1q_%.1fchieff' %chieff_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Uncertainty in log rate ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    low = np.quantile(log_rate, 0.05, axis=0)
    high = np.quantile(log_rate, 0.95, axis=0)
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
    cbar.set_label(r'$95\%-5\%$ CI on log-rate')
    #cbar.set_ticks(np.logspace(0,1,2))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$m_1\ [\mathrm{M}_\odot]$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$q$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'Uncertainty')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/error_logR_m1q_%.1fchieff' %chieff_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')



def plot_maps_qchieff(log_d2N_inferred, kappas_inferred,
                      zeval, m1_eval,
                      xgrid, ygrid,
                      plot_filename):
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


    ## Median log number of events ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(log_d2N_inferred, 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=-20,vmax=5)
    c = ax.pcolormesh(xgrid, ygrid, median.T,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'Median log(d2N/dqd$\chi$)')
    #cbar.set_ticks(np.linspace(-20,5,6))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$\chi_\mathrm{eff}$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'$\Delta(m_1,q,\chi_\mathrm{eff})\times\Delta(\kappa)$')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/median_logN_qchieff_%.1fm1' %m1_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log pdf ##
    estimated_num_events = np.sum(np.exp(log_d2N_inferred), axis=(1,2)) *dx *dy
    log_d2n_inferred = log_d2N_inferred -np.log(estimated_num_events[:,None,None])
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(log_d2n_inferred, 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    norm = mpl.colors.Normalize(vmin=-20,vmax=0)
    c = ax.pcolormesh(xgrid, ygrid, median.T,
                      cmap=cmap,
                      norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'Median ln(pdf)')
    cbar.set_ticks(np.linspace(-20,0,5))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$\chi_\mathrm{eff}$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'$\Delta(m_1,q,\chi_\mathrm{eff})\times\Delta(\kappa)$')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/median_logn_qchieff_%.1fm1' %m1_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Median log rate ##
    toRate_at_zeval = np.exp([
        z_log_pdf(zeval, kap)
        for kap in kappas_inferred
        ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)
    log_rate = log_d2N_inferred +np.log(toRate_at_zeval)

    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    median = np.quantile(log_rate, 0.5, axis=0)
    #print(median.min(), median.max())
    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=-20,vmax=5)
    c = ax.pcolormesh(xgrid, ygrid, median.T,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    #cbar.set_label(r'Median ln($\mathrm{d}^2\mathcal{R}/\mathrm{d}m_1\mathrm{d}q\ \times 1\mathrm{M}_\odot.\mathrm{Gpc}^{3}.\mathrm{yr})$' + '\nat $z=%.1f$' %zeval)
    cbar.set_label(r'Median log-rate at $z=%.1f,m_1=%.1f\ \mathrm{M}_\odot$' %(zeval,m1_eval))
    #cbar.set_ticks(np.linspace(-20,5,6))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$\chi_\mathrm{eff}$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'$\Delta(m_1,q,\chi_\mathrm{eff})\times\Delta(\kappa)$')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/median_logR_qchieff_%.1fm1' %m1_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Uncertainty in log density of events ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    low = np.quantile(log_d2n_inferred, 0.05, axis=0)
    high = np.quantile(log_d2n_inferred, 0.95, axis=0)
    diff = high - low
    #print(diff.min(), diff.max())
    cmap = plt.get_cmap('magma')
    #norm = mpl.colors.LogNorm(vmin=1,vmax=5e1)
    c = ax.pcolormesh(xgrid, ygrid, diff.T,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'$95\%-5\%$ CI on ln(pdf)')
    #cbar.set_ticks(np.logspace(0,1,2))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$\chi_\mathrm{eff}$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'Uncertainty')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/error_logn_qchieff_%.1fm1' %m1_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


    ## Uncertainty in log rate ##
    fig, ax = plt.subplots(1, 1, figsize=(3.,3.))
    low = np.quantile(log_rate, 0.05, axis=0)
    high = np.quantile(log_rate, 0.95, axis=0)
    diff = high - low
    #print(diff.min(), diff.max())
    cmap = plt.get_cmap('magma')
    #norm = mpl.colors.LogNorm(vmin=1,vmax=5e1)
    c = ax.pcolormesh(xgrid, ygrid, diff.T,
                      cmap=cmap,
                      #norm=norm,
                      )
    c.set_edgecolor("face")
    cbar = fig.colorbar(c, ax=ax, fraction=0.045)
    cbar.set_label(r'$95\%-5\%$ CI on log-rate')
    #cbar.set_ticks(np.logspace(0,1,2))
    cbar.ax.tick_params(labelsize=0.8*fs)
    ax.set_xlabel(r'$q$')
    ax.set_xlim(xgrid.min(), xgrid.max())
    ax.set_ylabel(r'$\chi_\mathrm{eff}$')
    ax.set_ylim(ygrid.min(), ygrid.max())
    ax.set_title(r'Uncertainty')
    ax.set_box_aspect(1)
    filename = '/'.join(plot_filename.split('/')[:-1])+'/error_logR_qchieff_%.1fm1' %m1_eval +plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)
    plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')


def plot_Nevents(log_d2N_inferred, xgrid, ygrid, 
                 plot_filename):
    """
    """
    X, Y = np.meshgrid(xgrid, ygrid)
    grid = np.c_[X.ravel(), Y.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]
    estimated_num_events = np.sum(np.exp(log_d2N_inferred), axis=(1,2)) *dx *dy

    ## Inferred total number of events in GWTC-5 ##
    gwtc5 = '/home/tristan-bruel/Documents/Science/LVK/gwtc5'
    zeval = 0.2
    spm_color = '#CD5C5C'
    wpm_color = '#2C5AA0'
    strong_bbh_O4b = PopulationResult(fname=f'{gwtc5}/popsummary_files/gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5')
    strong_bbh_O4b_z_grid, strong_bbh_O4b_Rz = strong_bbh_O4b.get_rates_on_grids('redshift')
    strong_bbh_O4b_z_grid = strong_bbh_O4b_z_grid.reshape((strong_bbh_O4b_z_grid.size, ))
    strong_bbh_O4b_m1_grid, strong_bbh_O4b_Rm1 = strong_bbh_O4b.get_rates_on_grids('mass_1')
    strong_bbh_O4b_m1_grid = strong_bbh_O4b_m1_grid.reshape((strong_bbh_O4b_m1_grid.size, ))
    strong_bbh_O4b_q_grid, strong_bbh_O4b_Rq = strong_bbh_O4b.get_rates_on_grids('mass_ratio')
    strong_bbh_O4b_q_grid = strong_bbh_O4b_q_grid.reshape((strong_bbh_O4b_q_grid.size, ))
    redshift_factor_strong_bbh_o4b = (1 + zeval)**(strong_bbh_O4b.get_hyperparameter_samples(hyperparameters=['lamb']))
    toRate_at_zeval = np.exp([
        z_log_pdf(zeval, kap)
        for kap in strong_bbh_O4b.get_hyperparameter_samples(hyperparameters=['lamb'])
        ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)
    strong_bbh_O4b_Nm1 = redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rm1 /toRate_at_zeval
    strong_bbh_O4b_Nq = redshift_factor_strong_bbh_o4b * strong_bbh_O4b_Rq /toRate_at_zeval
    Nevents_gwtc5 = np.sum(strong_bbh_O4b_Nm1, axis=1) *(strong_bbh_O4b_m1_grid[1]-strong_bbh_O4b_m1_grid[0])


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
    bins = np.linspace(0,10,101)
    ## My inference ##
    hist, _ = np.histogram(np.log10(estimated_num_events), bins=bins, density=True)
    ax.stairs(hist, bins,
              color='forestgreen', fill=False,
              label='Delaunay',
              )
    ## GWTC-5 ##
    hist, _ = np.histogram(np.log10(Nevents_gwtc5), bins=bins, density=True)
    ax.stairs(hist, bins,
              color=spm_color, fill=False,
              label='Default BBH, GWTC-5.0',
              )


    ax.set_xlabel('log(Estimated number of events at z=%.1f)' %zeval)
    ax.set_ylabel('pdf')
    ax.legend(loc='best')
    ax.set_box_aspect(1)

    filename = '/'.join(plot_filename.split('/')[:-1])+'/Nevents'+plot_filename.split('/')[-1]
    #plt.savefig(filename, bbox_inches='tight', dpi=1200)



def plot_marginals(log_d2N_inferred, kappas_inferred,
                   zeval, chieff_eval,
                   xgrid, ygrid,
                   priors, plot_filename):
    """
    """
    X0, Y0, Z0 = np.meshgrid(xgrid, ygrid, np.array([chieff_eval]))
    grid0 = np.c_[X0.ravel(), Y0.ravel(), Z0.ravel()]
    dx = xgrid[1] - xgrid[0]
    dy = ygrid[1] - ygrid[0]

    # Marginal inferred rates
    toRate_at_zeval = np.exp([
        z_log_pdf(zeval, kap)
        for kap in kappas_inferred
        ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)
    log_rate = log_d2N_inferred +np.log(toRate_at_zeval)

    dRdx_inf = np.sum(np.exp(log_rate), axis=1) *dy
    dRdy_inf = np.sum(np.exp(log_rate), axis=2) *dx
    inferred_rates = [dRdx_inf, dRdy_inf]

    ## Prior rate ##
    print('Computing prior rates over a grid...')
    log_d2N_prior = np.zeros((len(priors), ygrid.shape[0], xgrid.shape[0]))
    kappas_prior = np.zeros((len(priors), ygrid.shape[0], xgrid.shape[0]))
    for ind in trange(len(priors)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(priors[ind])
        log_d2N_prior[ind] = this_delo.interpolate(grid0).reshape(ygrid.shape[0], xgrid.shape[0])
        kappas_prior[ind] = this_delo.interpolate_kappas(grid0).reshape(ygrid.shape[0], xgrid.shape[0])
    # Marginals
    toRate_at_zeval_prior = np.exp([
        z_log_pdf(zeval, kap)
        for kap in kappas_prior
        ]) *(1+zeval)/(dVc_spline(zeval)*Tobs)
    log_rate = log_d2N_prior +np.log(toRate_at_zeval_prior)
    dRdx_prior = np.sum(np.exp(log_rate), axis=1) *dy
    dRdy_prior = np.sum(np.exp(log_rate), axis=2) *dx
    prior_rates = [dRdx_prior, dRdy_prior]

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
    y_labels = [
            r'$\mathrm{d}\mathcal{R}/\mathrm{d}m_1|_{z=%.1f, \chi_\mathrm{eff}=%.1f}\ [\mathrm{M}_\odot\mathrm{Gpc}^{-3}\mathrm{yr}^{-1}]$' %(zeval,chieff_eval),
            r'$\mathrm{d}\mathcal{R}/\mathrm{d}q|_{z=%.1f, \chi_\mathrm{eff}=%.1f}\ [\mathrm{Gpc}^{-3}\mathrm{yr}^{-1}]$' %(zeval,chieff_eval),
            ]
    ymins = [1e-4, 1e-1]
    ymaxs = [2e1, 5e2]
    for n in range(2):
        fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

        low_inf = np.quantile(inferred_rates[n], 0.05, axis=0)
        median_inf = np.quantile(inferred_rates[n], 0.5, axis=0)
        high_inf = np.quantile(inferred_rates[n], 0.95, axis=0)
        ax.plot(grids[n], median_inf, color="firebrick")
        ax.fill_between(grids[n], low_inf, high_inf,
                        color="firebrick", alpha=0.5,
                        label='Inferred',
                        )

        low_prior = np.quantile(prior_rates[n], 0.05, axis=0)
        median_prior = np.quantile(prior_rates[n], 0.5, axis=0)
        high_prior = np.quantile(prior_rates[n], 0.95, axis=0)
        ax.plot(grids[n], median_prior, color="forestgreen", alpha=0.5)
        ax.fill_between(grids[n], low_prior, high_prior,
                        color="forestgreen", alpha=0.1,
                        label='Prior',
                        )

        ax.set_xlabel(x_labels[n])
        ax.set_xlim(xmin=grids[n].min(),xmax=grids[n].max())
        ax.set_ylabel(y_labels[n])
        ax.set_yscale('log')
        ax.set_ylim(ymin=ymins[n], ymax=ymaxs[n])
        if n==0:
            ax.legend(loc='upper right')
        ax.set_box_aspect(1)

        filename = '/'.join(plot_filename.split('/')[:-1])+'/dRd%s_%.1fz_%.1fchieff'%(['m1','q'][n],zeval,chieff_eval)+plot_filename.split('/')[-1]
        #plt.savefig(filename, bbox_inches='tight', dpi=1200)
        plt.savefig(filename.replace('png','pdf'), format='pdf', bbox_inches='tight')



def plot_corner(triangulations, 
                m1_eval, q_eval, chieff_eval, z_eval,
                xgrid, ygrid, zgrid,
                kmin, kmax,
                plot_filename):

    FULLPAGE_WIDTH = 8.0
    #COLORS = {"pixelpop": "#2563eb", "parametric": "#ef4444"}
    LVK_color = "#ef4444"
    Delaunay_color = "royalblue"

    #dm1 = xgrid[1] - xgrid[0]
    dm1 = np.diff(xgrid)
    dm1 = np.append(dm1, dm1[-1] *dm1[-1]/dm1[-2])
    dq = ygrid[1] - ygrid[0]
    dchi = zgrid[1] - zgrid[0]

    # Plotting parameters
    fs = 10
    lw = 1.4
    plt.rcParams['font.size']=fs
    plt.rcParams['font.family']='serif'
    #plt.rcParams['font.serif']='cmr10'
    #plt.rcParams['mathtext.fontset']='cm'
    plt.rcParams['axes.unicode_minus']=False
    plt.rcParams['axes.formatter.use_mathtext']=True
    plt.rcParams['text.usetex']=True
    plt.rcParams['lines.linewidth']=lw
    plt.rcParams['xtick.labelsize']=fs
    plt.rcParams['ytick.labelsize']=fs
    plt.rcParams['legend.fontsize']=.9*fs


    gwtc6 = '/home/tristan-bruel/Documents/Science/LVK/gwtc6'
    LVK_results = PopulationResult(fname=f'{gwtc6}/DefaultBBHs_Baseline_VarCut1.h5')
    LVK_lamb = LVK_results.get_hyperparameter_samples(hyperparameters=["lamb"])
    LVK_spin_results = PopulationResult(fname=f'{gwtc6}/BivSkewNorm_VarCut1.h5')
    LVK_spin_rate = LVK_spin_results.get_hyperparameter_samples(hyperparameters=["rate"])
    LVK_spin_kappa = LVK_spin_results.get_hyperparameter_samples(hyperparameters=["kappa"])
    

    fig, axes = plt.subplots(
                4, 4, figsize=(FULLPAGE_WIDTH, FULLPAGE_WIDTH * 1.1),
                sharex="col", #constrained_layout=True
            )
    fig.subplots_adjust(wspace=0.1, hspace=0.1)

    cmap = plt.get_cmap('magma')
    norm = mpl.colors.Normalize(vmin=-20, vmax=0)

    names = ['m1', 'q', 'chieff', 'z']
    for i, yname in enumerate(names):
        for j, xname in enumerate(names):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue

    ## M1-Q ##
    ax = axes[1,0]
    # Compute differential merger rate on a grid at fixed chi_eff
    X, Y, Z = np.meshgrid(xgrid, ygrid, np.array([chieff_eval]))
    grid = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    log_d2N_dm1dq = np.zeros((len(selected_tris), ygrid.shape[0], xgrid.shape[0]))
    kappas_dm1dq = np.zeros((len(selected_tris), ygrid.shape[0], xgrid.shape[0]))
    print('Computing inferred rates over a grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(all_triangulations[tri_ind])
        log_d2N_dm1dq[ind] = this_delo.interpolate(grid).reshape(ygrid.shape[0], xgrid.shape[0])
        kappas_dm1dq[ind] = this_delo.interpolate_kappas(grid).reshape(ygrid.shape[0], xgrid.shape[0])
    # temporary fix for kappa extrapolation
    kappas_dm1dq[kappas_dm1dq<kmin]=kmin
    kappas_dm1dq[kappas_dm1dq>kmax]=kmax
    # median log rate
    toRate_at_zeval = np.exp([
        z_log_pdf(z_eval, kap)
        for kap in kappas_dm1dq
        ]) *(1+z_eval)/(dVc_spline(z_eval)*Tobs)
    log_d2Rdm1dq = log_d2N_dm1dq +np.log(toRate_at_zeval)

    median = np.quantile(log_d2Rdm1dq, 0.5, axis=0)
    #median = np.quantile(np.exp(log_rate), 0.5, axis=0)
    #median = np.log(median /np.max(median))
    print(median.min(), median.max())
    c = ax.pcolormesh(xgrid, ygrid, median,
                      cmap=cmap,
                      #norm=norm,
                      )
    #c = ax.contourf(xgrid, ygrid, median, 
    #                levels=20, cmap=cmap,
    #                )
    c.set_edgecolor("face")
    ax.set_xlim(3,150)
    ax.set_xscale('log')
    ax.set_ylabel(r"$q$")
    ax.set_ylim(0,1)
    ax.set_box_aspect(1)


    ## M1 marginal ##
    ax = axes[0,0]
    LVK_m1_grid, LVK_Rm1 = LVK_results.get_rates_on_grids('mass_1')
    LVK_m1_grid = np.asarray(LVK_m1_grid[0]).reshape(-1)
    LVK_Rm1 = LVK_Rm1* (1 + z_eval) ** np.asarray(LVK_lamb).reshape(-1, 1)
    lower, upper = np.percentile(LVK_Rm1, [5, 95], axis=0)
    ax.plot(LVK_m1_grid, np.median(LVK_Rm1, axis=0), color=LVK_color)
    ax.fill_between(LVK_m1_grid, lower, upper,
                    color=LVK_color, alpha=0.3
                    )
    dRdm1 = np.sum(np.exp(log_d2Rdm1dq) *dq, axis=1)
    low_inf = np.quantile(dRdm1, 0.05, axis=0)
    median_inf = np.quantile(dRdm1, 0.5, axis=0)
    high_inf = np.quantile(dRdm1, 0.95, axis=0)
    ax.plot(xgrid, median_inf, color=Delaunay_color)
    ax.fill_between(xgrid, low_inf, high_inf,
                    color=Delaunay_color, alpha=0.2,
                    )
    ax.set_xlim(3,150)
    ax.set_xscale('log')
    ax.set_ylabel(r"$ {\rm d}\mathcal{R}/{\rm d} m_1 |_{z=0.2}$"+'\n'+r"$[{\rm Gpc}^{-3} {\rm yr}^{-1} {\rm M}_{\odot}^{-1}]$")
    ax.set_ylim(1e-4, 20)
    ax.set_yscale('log')
    ax.yaxis.set_tick_params(labelright=True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_box_aspect(1)


    ## Q marginal ##
    ax = axes[1,1]
    LVK_q_grid, LVK_Rq = LVK_results.get_rates_on_grids('mass_ratio')
    LVK_q_grid = np.asarray(LVK_q_grid[0]).reshape(-1)
    LVK_Rq = LVK_Rq* (1 + z_eval) ** np.asarray(LVK_lamb).reshape(-1, 1)
    lower, upper = np.percentile(LVK_Rq, [5, 95], axis=0)
    ax.plot(LVK_q_grid, np.median(LVK_Rq, axis=0), color=LVK_color)
    ax.fill_between(LVK_q_grid, lower, upper,
                    color=LVK_color, alpha=0.3
                    )
    dRdq = np.sum(np.exp(log_d2Rdm1dq) *dm1, axis=2)
    low_inf = np.quantile(dRdq, 0.05, axis=0)
    median_inf = np.quantile(dRdq, 0.5, axis=0)
    high_inf = np.quantile(dRdq, 0.95, axis=0)
    ax.plot(ygrid, median_inf, color=Delaunay_color)
    ax.fill_between(ygrid, low_inf, high_inf,
                    color=Delaunay_color, alpha=0.2,
                    )
    ax.set_xlim(0,1)
    ax.set_ylabel(r"${\rm d}\mathcal{R}/{\rm d}q|_{z=0.2}$"+'\n'+r"$[{\rm Gpc}^{-3} {\rm yr}^{-1}]$")
    ax.set_ylim(0.11,500)
    ax.set_yscale('log')
    ax.yaxis.set_tick_params(labelright=True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_box_aspect(1)

    del log_d2N_dm1dq, log_d2Rdm1dq, kappas_dm1dq

    ## M1-Chi_eff ##
    ax = axes[2,0]
    # Compute differential merger rate on a grid at fixed mass ratio
    X, Y, Z = np.meshgrid(xgrid, np.array([q_eval]), zgrid)
    grid = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    log_d2N_dm1dchi = np.zeros((len(selected_tris), xgrid.shape[0], zgrid.shape[0]))
    kappas_dm1dchi = np.zeros((len(selected_tris), xgrid.shape[0], zgrid.shape[0]))
    print('Computing inferred rates over a grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(all_triangulations[tri_ind])
        log_d2N_dm1dchi[ind] = this_delo.interpolate(grid).reshape(xgrid.shape[0], zgrid.shape[0])
        kappas_dm1dchi[ind] = this_delo.interpolate_kappas(grid).reshape(xgrid.shape[0], zgrid.shape[0])
    # temporary fix for kappa extrapolation
    kappas_dm1dchi[kappas_dm1dchi<kmin]=kmin
    kappas_dm1dchi[kappas_dm1dchi>kmax]=kmax
    # median log rate
    toRate_at_zeval = np.exp([
        z_log_pdf(z_eval, kap)
        for kap in kappas_dm1dchi
        ]) *(1+z_eval)/(dVc_spline(z_eval)*Tobs)
    log_d2Rdm1dchi = log_d2N_dm1dchi +np.log(toRate_at_zeval)

    median = np.quantile(log_d2Rdm1dchi, 0.5, axis=0)
    #median = np.quantile(np.exp(log_rate), 0.5, axis=0)
    #median = np.log(median /np.max(median))
    print(median.min(), median.max())
    c = ax.pcolormesh(xgrid, zgrid, median.T,
                      cmap=cmap,
                      #norm=norm,
                      )
    ax.set_xlim(3,150)
    ax.set_xscale('log')
    ax.tick_params(axis="y", labelleft=0 == 0)
    ax.set_ylabel(r"$\chi_{\rm eff}$")
    ax.set_ylim(-0.6,0.6)
    ax.set_box_aspect(1)

    del log_d2N_dm1dchi, log_d2Rdm1dchi, kappas_dm1dchi

    ## Q-Chi_eff ##
    ax = axes[2,1]
    # Compute differential merger rate on a grid at fixed primary mass
    X, Y, Z = np.meshgrid(np.array([m1_eval]), ygrid, zgrid)
    grid = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    log_d2N_dqdchi = np.zeros((len(selected_tris), ygrid.shape[0], zgrid.shape[0]))
    kappas_dqdchi = np.zeros((len(selected_tris), ygrid.shape[0], zgrid.shape[0]))
    print('Computing inferred rates over a grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(all_triangulations[tri_ind])
        log_d2N_dqdchi[ind] = this_delo.interpolate(grid).reshape(ygrid.shape[0], zgrid.shape[0])
        kappas_dqdchi[ind] = this_delo.interpolate_kappas(grid).reshape(ygrid.shape[0], zgrid.shape[0])
    # temporary fix for kappa extrapolation
    kappas_dqdchi[kappas_dqdchi<kmin]=kmin
    kappas_dqdchi[kappas_dqdchi>kmax]=kmax
    # median log rate
    toRate_at_zeval = np.exp([
        z_log_pdf(z_eval, kap)
        for kap in kappas_dqdchi
        ]) *(1+z_eval)/(dVc_spline(z_eval)*Tobs)
    log_d2Rdqdchi = log_d2N_dqdchi +np.log(toRate_at_zeval)

    median = np.quantile(log_d2Rdqdchi, 0.5, axis=0)
    #median = np.quantile(np.exp(log_rate), 0.5, axis=0)
    #median = np.log(median /np.max(median))
    print(median.min(), median.max())
    c = ax.pcolormesh(ygrid, zgrid, median.T,
                      cmap=cmap,
                      #norm=norm,
                      )
    ax.set_xlim(0,1)
    ax.set_ylim(-0.6,0.6)
    ax.tick_params(axis="y", labelleft=1==0)
    ax.set_box_aspect(1)

    del log_d2N_dqdchi, log_d2Rdqdchi, kappas_dqdchi

    ## Chi_eff marginal ##
    ax = axes[2,2]
    LVK_chi_grid, LVK_Rchi = LVK_spin_results.get_rates_on_grids('chi_eff')
    LVK_chi_grid = np.asarray(LVK_chi_grid[0]).reshape(-1)
    LVK_Rchi = LVK_Rchi *np.asarray(LVK_spin_rate).reshape(-1, 1) *(1 + z_eval) ** np.asarray(LVK_spin_kappa).reshape(-1, 1)
    lower, upper = np.percentile(LVK_Rchi, [5, 95], axis=0)
    ax.plot(LVK_chi_grid, np.median(LVK_Rchi, axis=0), color=LVK_color)
    ax.fill_between(LVK_chi_grid, lower, upper,
                    color=LVK_color, alpha=0.3
                    )
    #dRdchi = np.sum(np.exp(log_rate) *dq *dm1[None,None,:,None], axis=(1,2))
    #low_inf = np.quantile(dRdchi, 0.05, axis=0)
    #median_inf = np.quantile(dRdchi, 0.5, axis=0)
    #high_inf = np.quantile(dRdchi, 0.95, axis=0)
    #ax.plot(zgrid, median_inf, color=Delaunay_color)
    #ax.fill_between(zgrid, low_inf, high_inf,
    #                color=Delaunay_color, alpha=0.2,
    #                )
    ax.set_xlim(0,1)
    ax.set_ylabel(r"${\rm d}\mathcal{R}/{\rm d}\chi_{\rm eff}|_{z=0.2}$"+'\n'+r"$[{\rm Gpc}^{-3} {\rm yr}^{-1}]$")
    ax.set_ylim(0.01,230)
    ax.tick_params(axis="y", labelleft=2 == 0)
    ax.yaxis.set_tick_params(labelright=True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_box_aspect(1)

    ## M1-Z ##
    ax = axes[3,0]
    #z_plot = np.linspace(0.01, z_max, 150)
    #norms = norms_spline(kappas_inferred)
    #dRzdm1 = np.array([
    #    np.sum(np.exp(log_d3N_inferred) *(1+z)**kappas_inferred /norms *dq *dchi, axis=(1,3)) /Tobs
    #    for z in tqdm(z_plot)
    #])
    #median = np.quantile(np.log(dRzdm1), 0.5, axis=1)
    #median = np.quantile(dRzdm1, 0.5, axis=1)
    #median = np.log(median /np.max(median))
    #print(median.min(), median.max())
    #c = ax.pcolormesh(xgrid, z_plot, median,
    #                  cmap=cmap,
                      #norm=norm,
    #                  )
    #c.set_edgecolor("face")
    ax.set_xlabel(r"$m_1\ [\mathrm{M}_\odot]$")
    ax.set_xlim(3,150)
    ax.set_xscale('log')
    ax.set_ylabel(r"$z$")
    ax.set_ylim(0.01,1.5)
    ax.set_box_aspect(1)


    ## Q-Z ##
    ax = axes[3,1]
    #dRzdq = np.array([
    #    np.sum(np.exp(log_d3N_inferred) *(1+z)**kappas_inferred /norms *dm1 *dchi, axis=(2,3)) /Tobs
    #    for z in tqdm(z_plot)
    #])
    #median = np.quantile(np.log(dRzdq), 0.5, axis=1)
    #median = np.quantile(dRzdq, 0.5, axis=1)
    #median = np.log(median /np.max(median))
    #print(median.min(), median.max())
    #c = ax.pcolormesh(ygrid, z_plot, median,
    #                  cmap=cmap,
                      #norm=norm,
    #                  )
    #c.set_edgecolor("face")
    ax.set_xlabel(r"$q$")
    ax.set_xlim(0,1)
    ax.set_ylim(0.01,1.5)
    ax.tick_params(axis="y", labelleft=1==0)
    ax.set_box_aspect(1)

    ## Chi_eff-Z ##
    ax = axes[3,2]

    ax.set_xlabel(r"$\chi_\mathrm{eff}$")
    ax.set_xlim(-0.6,0.6)
    ax.set_ylim(0.01,1.5)
    ax.tick_params(axis="y", labelleft=2==0)
    ax.set_box_aspect(1)


    ## R(z) ##
    ax = axes[3,3]
    LVK_z_grid, LVK_Rz = LVK_results.get_rates_on_grids('redshift')
    LVK_z_grid = np.asarray(LVK_z_grid[0]).reshape(-1)
    lower, upper = np.percentile(LVK_Rz, [5, 95], axis=0)
    ax.plot(LVK_z_grid, np.median(LVK_Rz, axis=0), color=LVK_color)
    ax.fill_between(LVK_z_grid, lower, upper,
                    color=LVK_color, alpha=0.3
                    )
    #Rz = (np.sum(dRzdm1 *dm1, axis=2)).T
    #low_Rz = np.quantile(Rz, 0.05, axis=0)
    #median_Rz = np.quantile(Rz, 0.5, axis=0)
    #high_Rz = np.quantile(Rz, 0.95, axis=0)
    #ax.plot(z_plot, median_Rz, color=Delaunay_color)
    #ax.fill_between(z_plot, low_Rz, high_Rz,
    #                color=Delaunay_color, alpha=0.2,
    #                )
    ax.set_xlabel(r"$z$")
    ax.set_xlim(0.01,1.5)
    ax.set_ylabel(r"${\cal R}(z)\,[\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}]$")
    ax.set_ylim(10,1000)
    ax.tick_params(axis="y", labelleft=3 == 0)
    ax.yaxis.set_tick_params(labelright=True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_yscale('log')
    ax.set_box_aspect(1)

    for k in (1, 2):
        axes[k, k].set_in_layout(False)

    cax = fig.add_axes((0.85, 0.40, 0.02, 0.40))
    bar = fig.colorbar(c, cax=cax, orientation="vertical")
    bar.set_label(r"${\rm ln}({\rm d}^2\mathcal{R}/{\rm d}\theta_1{\rm d}\theta_2)$")
    bar.set_ticks([])
    #bar.set_label(r"${\rm ln}({\rm d}^2\mathcal{R}/{\rm d}\theta_1{\rm d}\theta_2 /{\rm max} {\rm d}^2\mathcal{R}/{\rm d}\theta_1{\rm d}\theta_2)$")
    bar.ax.grid(False)
    handles = [
        Line2D([], [], color=LVK_color, linewidth=5,
               label=r"\textsc{Default BBH-6}"),
        Line2D([], [], color=Delaunay_color, linewidth=5,
               label=r"$\Delta(m_1,q,\chi{\rm eff})\times\Delta(\kappa)$"),
    #    Line2D([], [], color="white", label="(Different models in each panel)", lw=5),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.8, 0.85),
               framealpha=0)

    fig.canvas.draw()
    for k in (1, 2):
        col = axes[3, k].get_position()
        row = axes[k, 0].get_position()
        axes[k, k].set_position([col.x0, row.y0, col.width, row.height])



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
    # Save dir
    parser.add_argument("--label", dest='label', help="Name of the directory to save results", type=str, default='./')
    # Random seed for mock population
    parser.add_argument("--seed", dest='seed', help="Random seed", type=int, default=42)
    # Initial Delaunay
    parser.add_argument("--start", dest='Nstart', help="Number of vertices in initial Delaunay", type=int, default=10)
    # Prior range
    parser.add_argument("--m1min", dest='m1_min', help="Lower range of the primary mass distribution", type=float, default=3.0)
    parser.add_argument("--m1max", dest='m1_max', help="Upper range of the primary mass distribution", type=float, default=150.0)
    parser.add_argument("--qmin", dest='q_min', help="Lower range of the mass ratio distribution", type=float, default=0.0)
    parser.add_argument("--qmax", dest='q_max', help="Upper range of the mass ratio distribution", type=float, default=1.0)
    parser.add_argument("--chieffmin", dest='chieff_min', help="Lower range of the effective spin magnitude distribution", type=float, default=-1.0)
    parser.add_argument("--chieffmax", dest='chieff_max', help="Upper range of the effective spin magnitude distribution", type=float, default=1.0)
    parser.add_argument("--wmin", dest='wmin', help="Lower range of the uniform distribution for the weights of vertices", type=int, default=-20)
    parser.add_argument("--wmax", dest='wmax', help="Upper range of the uniform distribution for the weights of vertices", type=int, default=15)
    parser.add_argument("--kappamin", dest='kmin', help="Lower range of the uniform distribution for kappa at each vertice", type=int, default=-3)
    parser.add_argument("--kappamax", dest='kmax', help="Upper range of the uniform distribution for kappa at each vertice", type=int, default=9)
    # Number of triangulations to use for plots
    parser.add_argument("--triangles", dest='Ntri', help="Number of triangulations to use for plotting", type=int, default=1_000)
    # Number of triangulations to use for plots
    parser.add_argument("--burn", dest='nburn', help="Burn", type=int, default=500)
    # Show the plots
    parser.add_argument("-p", dest='show_plots', action='store_true', help="Show plots")
    args = parser.parse_args()
    nburn = args.nburn

    np.random.seed(args.seed)

    # READ data and injections
    parameter_keys = ["m1", "z", "q", "chi_eff"]
    samples_outfile = "../../gwax_samples/gwtc5_samples_chieff.npz"
    if os.path.exists(samples_outfile):
        print('Loading samples from:', samples_outfile)
        data_file = np.load(samples_outfile)
        observed_events = np.vstack([data_file[key + "s"] for key in parameter_keys]).T
        event_logpriors = np.log(data_file["priors"])
        num_events = int(data_file["nevents"])
        num_samples = int(data_file["nsamples"])
        print(
            f"Running with {num_events} events × {num_samples} samples = {num_events*num_samples} total samples"
        )
        barycenters = observed_events.reshape(num_events, num_samples, len(parameter_keys)).mean(axis=1)
    else:
        raise ValueError("File %s could not be found." %samples_outfile)

    inj_outfile = "../../gwax_samples/gwtc5_injections_full_chieff.npz"
    if os.path.exists(inj_outfile):
        print('Loading samples from:', inj_outfile)
        injections_file = np.load(inj_outfile)
        Tobs = injections_file['analysis_time'] # in years
    else:
        raise ValueError("File %s could not be found." %inj_outfile)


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


    # Some properties of the delaunay sampling scheme
    branch_names = ["tri", "corner_w", "corner_kappa"]
    ndims = dict(zip(branch_names, [5, 8, 8]))
    nleaves_min = dict(zip(branch_names, [4, 1, 1]))
    nleaves_max = dict(zip(branch_names, [100, 1, 1]))

    # Set priors
    priors = set_priors(corners, w_min=args.wmin, w_max=args.wmax)


    # Load triangulations from prior
    filename = 'prior_triangulations.npy'
    prior_outfile = os.path.join(data_dir, filename)
    if os.path.exists(prior_outfile):
        print('Loading prior triangulations from', prior_outfile)
        triangulations_prior = np.load(prior_outfile, allow_pickle=True)
    else:
        raise ValueError('File %s could not be found.' %prior_outfile)


    # Get results from sampling
    backend_file = f"{args.label}/backend"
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
    all_triangulations = []
    for t in range(backend.ntemps):
        triangulations =  [
                chain["tri"][step, t, walker][inds["tri"][step, t, walker]]
                for step, walker in product(range(nburn,nsteps), range(backend.nwalkers))
                ]
        corner_weights = np.array([
            chain["corner_w"][step, t, walker]
            for step, walker in product(range(nburn,nsteps), range(backend.nwalkers))
            ])
        corner_kappas = np.array([
            chain["corner_kappa"][step, t, walker]
            for step, walker in product(range(nburn,nsteps), range(backend.nwalkers))
            ])
        all_triangulations.extend([
                np.vstack([
                    triangulations[ind],
                    np.c_[corners, corner_weights[ind].T, corner_kappas[ind].T]
                    ])
                for ind in range(len(triangulations))
                ])
    print('Total number of triangulations after burning: %i' %(len(all_triangulations)))
    selected_tris = np.random.choice(len(all_triangulations), size=args.Ntri, replace=False)

    # Plot final delaunay of one walker
    #temp = 0
    #walker = -1
    #final_proposal = {"tri":last_sample.branches["tri"].coords[temp, walker, last_sample.branches["tri"].inds[temp, walker]]
    #                  } | {
    #                    "corner_w": last_sample.branches["corner_w"].coords[temp, walker]
    #                    }
    #outfile = os.path.join(plot_dir, 'FinalDelaunayProposal_seed_%i.png' %(args.seed))
    #plot_delaunay(barycenters[:,(0,2)], final_proposal, corners, wmin=args.wmin, wmax=args.wmax,
    #              title=r'Delaunay Proposal', outfile=outfile,
    #              )

    # Plot some diagnostics of the sampling
    plot_filename = os.path.join(plot_dir, '_m1qchieff_kappa_seed_%i.png' %(args.seed))
    #plot_diagnostics(backend, nburn=nburn, 
    #                 wmin=args.wmin, wmax=args.wmax, 
    #                 kmin=args.kmin, kmax=args.kmax, 
    #                 plot_filename=plot_filename,
    #                 )

    # Compute differential merger rate on a grid at fixed chi_eff
    """
    chieff_eval = 0.05
    m1_grid = np.linspace(m1_min, m1_max, 148)
    q_grid = np.linspace(q_min, q_max, 101)
    X0, Y0, Z0 = np.meshgrid(m1_grid, q_grid, np.array([chieff_eval]))
    grid0 = np.c_[X0.ravel(), Y0.ravel(), Z0.ravel()]
    log_d2N_dm1dq_inferred = np.zeros((len(selected_tris), q_grid.shape[0], m1_grid.shape[0]))
    kappas_dm1dq_inferred = np.zeros((len(selected_tris), q_grid.shape[0], m1_grid.shape[0]))
    print('Computing inferred rates over a grid...')
    for ind, tri_ind in enumerate(tqdm(selected_tris)):
        this_delo = delaunaytor.CPUDelaunayInterpolator()
        this_delo.triangulate(all_triangulations[tri_ind])
        log_d2N_dm1dq_inferred[ind] = this_delo.interpolate(grid0).reshape(q_grid.shape[0], m1_grid.shape[0])
        kappas_dm1dq_inferred[ind] = this_delo.interpolate_kappas(grid0).reshape(q_grid.shape[0], m1_grid.shape[0])
    # Temporary fix for kappa extrapolation
    kappas_dm1dq_inferred[kappas_dm1dq_inferred<args.kmin] = args.kmin
    kappas_dm1dq_inferred[kappas_dm1dq_inferred>args.kmax] = args.kmax

    # Plot the estimated number of events
    #plot_Nevents(log_d2N_dm1dq_inferred, m1_grid, q_grid, 
    #             plot_filename=plot_filename,
    #             )
    
    # Plot the reconstructed 2D distributions
    plot_maps_m1q(log_d2N_dm1dq_inferred, kappas_dm1dq_inferred, 
                  zeval=0.2, chieff_eval=chieff_eval,
                  xgrid=m1_grid, ygrid=q_grid,
                  plot_filename=plot_filename,
                  )

    # Plot the marginal distributions
    plot_marginals(log_d2N_dm1dq_inferred, kappas_dm1dq_inferred,
                   zeval=0.2, chieff_eval=chieff_eval,
                   xgrid=m1_grid, ygrid=q_grid, 
                   priors=triangulations_prior, 
                   plot_filename=plot_filename)

    """
    """
    # Compute differential merger rate on a grid at fixed m1
    for m1_eval in [10,35]:
        q_grid = np.linspace(q_min, q_max, 101)
        chieff_grid = np.linspace(chieff_min, chieff_max, 100)
        X0, Y0, Z0 = np.meshgrid(np.array([m1_eval]), q_grid, chieff_grid) 
        grid0 = np.c_[X0.ravel(), Y0.ravel(), Z0.ravel()]
        log_d2N_dqdchi_inferred = np.zeros((len(selected_tris), q_grid.shape[0], chieff_grid.shape[0]))
        kappas_dqdchi_inferred = np.zeros((len(selected_tris), q_grid.shape[0], chieff_grid.shape[0]))
        print('Computing inferred rates over a grid...')
        for ind, tri_ind in enumerate(tqdm(selected_tris)):
            this_delo = delaunaytor.CPUDelaunayInterpolator()
            this_delo.triangulate(all_triangulations[tri_ind])
            log_d2N_dqdchi_inferred[ind] = this_delo.interpolate(grid0).reshape(q_grid.shape[0], chieff_grid.shape[0])
            kappas_dqdchi_inferred[ind] = this_delo.interpolate_kappas(grid0).reshape(q_grid.shape[0], chieff_grid.shape[0])
        # Temporary fix for kappa extrapolation
        kappas_dqdchi_inferred[kappas_dqdchi_inferred<args.kmin] = args.kmin
        kappas_dqdchi_inferred[kappas_dqdchi_inferred>args.kmax] = args.kmax

        # Plot the reconstructed 2D distributions
        plot_maps_qchieff(log_d2N_dqdchi_inferred, kappas_dqdchi_inferred,
                          zeval=0.2, m1_eval=m1_eval,
                          xgrid=q_grid, ygrid=chieff_grid,
                          plot_filename=plot_filename,
                          )
    """
    
    triangulations = np.array(all_triangulations, dtype='object')[selected_tris]
    #m1_grid = np.linspace(m1_min, m1_max, 148)
    m1_grid = np.logspace(np.log10(m1_min), np.log10(m1_max), 148)
    q_grid = np.linspace(q_min, q_max, 101)
    chieff_grid = np.linspace(chieff_min, chieff_max, 201)
    plot_corner(triangulations=triangulations,
                m1_eval=10, q_eval=0.8, chieff_eval=0.05, z_eval=0.2,
                xgrid=m1_grid, ygrid=q_grid, zgrid=chieff_grid,
                kmin=args.kmin, kmax=args.kmax,
                plot_filename=plot_filename)

    if args.show_plots:
        plt.show()
