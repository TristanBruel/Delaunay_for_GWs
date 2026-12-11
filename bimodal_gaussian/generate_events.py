import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib as mpl

import os
import argparse

from scipy import stats
from scipy.stats import gaussian_kde



class MixtureModel:
    """Simple mixture of two scipy distributions."""
    
    def __init__(self, dist1, dist2, weight1):
        """
        Initialize mixture model.
        
        Parameters:
        -----------
        dist1, dist2 : scipy.stats distribution objects
            Two scipy distributions to mix
        weight1 : float
            Weight for first distribution (0 < weight1 < 1)
            Weight for second distribution will be (1 - weight1)
        """
        self.dist1 = dist1
        self.dist2 = dist2
        self.weight1 = weight1
        self.weight2 = 1 - weight1
    
    def rvs(self, size):
        # Determine how many samples from each distribution
        n_from_dist1 = np.random.binomial(size, self.weight1)
        n_from_dist2 = size - n_from_dist1
        
        # Sample from each distribution
        samples1 = self.dist1.rvs(size=n_from_dist1) if n_from_dist1 > 0 else np.array([])
        samples2 = self.dist2.rvs(size=n_from_dist2) if n_from_dist2 > 0 else np.array([])
        
        # Combine and shuffle
        all_samples = np.concatenate([samples1, samples2])
        np.random.shuffle(all_samples)
        
        return all_samples
    
    def pdf(self, x):
        """
        Evaluate the probability density function of the mixture.
        
        Parameters:
        -----------
        x : array_like
            Points at which to evaluate the PDF
            
        Returns:
        --------
        numpy.ndarray
            PDF values at the given points
        """
        x = np.asarray(x)
        return self.weight1 * self.dist1.pdf(x) + self.weight2 * self.dist2.pdf(x)
    
    def cdf(self, x):
        """
        Evaluate the cumulative distribution function of the mixture.
        
        Parameters:
        -----------
        x : array_like
            Points at which to evaluate the CDF
            
        Returns:
        --------
        numpy.ndarray
            CDF values at the given points
        """
        x = np.asarray(x)
        return self.weight1 * self.dist1.cdf(x) + self.weight2 * self.dist2.cdf(x)


def generate_pop(mu1, cov1, mu2, cov2, weight1=0.5):
    """
    Generate a population that is a mixture model of two multivariate normal dist (scipy).

    Parameters:
    -----------
    mu1 : array
        Mean of the first distribution
    cov1 : array
        Symmetric positive (semi)definite covariance matrix of the first distribution
    mu2 : array
        Mean of the second distribution
    cov2 : array
        Symmetric positive (semi)definite covariance matrix of the second distribution

    Returns:
    --------
    MixtureModel
    """
    pop = MixtureModel(
        dist1 = stats.multivariate_normal(mu1, cov1),
        dist2 = stats.multivariate_normal(mu2, cov2),
        weight1 = weight1,
    )
    return pop


def plot_pdf(pop, plot3d=False, outfile=None):
    """
    Plot the 2d pdf of the population.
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

    if plot3d:
    # 3D plot
        fig = plt.figure(figsize=(3.,3.))
        ax = plt.axes(projection='3d')
    else:
    # 2D plot
        fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

    xgrid = np.linspace(-10,10,201)
    ygrid = np.linspace(-10,10,201)
    dx = xgrid[1]-xgrid[0]
    dy = ygrid[1]-ygrid[0]
    X, Y = np.meshgrid(xgrid, ygrid)
    pdf = pop.pdf(np.array([X.flatten(),Y.flatten()]).T)
    pdf = pdf.reshape(X.shape)
    #print(np.log(pdf).min(),np.log(pdf).max())
    #print(np.sum(pdf) *dx *dy)

    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=0., vmax=0.08)
    norm = mpl.colors.Normalize(vmin=-20, vmax=-2)
    pdf[np.log(pdf)<-20] = np.exp(-20)
    
    if plot3d:
        surf = ax.plot_surface(X, Y, np.log(pdf), 
                               rstride=1, cstride=1, 
                               cmap=cmap, edgecolor='none',
                               )
        ax.set_xlabel(r'x')
        ax.set_xlim(-10,10)
        ax.set_ylabel(r'y')
        ax.set_ylim(-10,10)
        ax.set_title(r"`Astro' population")
        ax.set_zticks([])
        cbar = fig.colorbar(surf, shrink=0.5)
        cbar.set_label(r'ln(pdf)')
        #cbar.set_ticks(np.linspace(0,0.08,9))
        cbar.set_ticks(np.linspace(-20,-2,7))
        cbar.ax.tick_params(labelsize=0.8*fs)
    else:
        cs = ax.contourf(X, Y, np.log(pdf),
                         cmap=cmap,
                         norm=norm,
                         #levels=np.linspace(0.,0.08,81),
                         levels=np.linspace(-20,-2,91),
                         )
        cs.set_edgecolor("face")
        #ax.contour(X, Y, pdf, colors='k')
        ax.set_xlabel(r'x')
        ax.set_xlim(-10,10)
        ax.set_ylabel(r'y')
        ax.set_ylim(-10,10)
        ax.set_title(r"`Astro' population")
        ax.set_box_aspect(1)
        cbar = fig.colorbar(cs, ax=ax, fraction=0.045)
        cbar.set_label(r'ln(pdf)')
        #cbar.set_ticks(np.linspace(0,0.08,9))
        cbar.set_ticks(np.linspace(-20,-2,7))
        cbar.ax.tick_params(labelsize=0.8*fs)


    #plt.savefig(outfile, bbox_inches='tight', dpi=1200)
    plt.savefig(outfile.replace('png','pdf'), format='pdf', bbox_inches='tight')

    return fig


def p_det(events, sigma=3):
    return np.exp(-np.sqrt(events[..., 0] ** 2 + events[..., 1] ** 2) / sigma)


def plot_pdet(pdet, plot3d=False, outfile=None):
    """
    Plot the 2d pdf of the detection probability.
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


    if plot3d:
    # 3D plot
        fig = plt.figure(figsize=(3.,3.))
        ax = plt.axes(projection='3d')
    else:
    # 2D plot
        fig, ax = plt.subplots(1, 1, figsize=(3.,3.))

    xgrid = np.linspace(-10,10,201)
    ygrid = np.linspace(-10,10,201)
    X, Y = np.meshgrid(xgrid, ygrid)
    data = pdet(np.array([X.flatten(),Y.flatten()]).T)
    data = data.reshape(X.shape)
    #print(np.log(data).min(),np.log(data).max())

    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=0., vmax=1.)
    norm = mpl.colors.Normalize(vmin=-5, vmax=0.)

    if plot3d:
        surf = ax.plot_surface(X, Y, np.log(data),
                               rstride=1, cstride=1, 
                               cmap=cmap, edgecolor='none',
                               )
        ax.set_xlabel(r'x')
        ax.set_xlim(-10,10)
        ax.set_ylabel(r'y')
        ax.set_ylim(-10,10)
        ax.set_zticks([])
        ax.set_title(r'Detection probability')
        cbar = fig.colorbar(surf, shrink=0.5)
        cbar.set_label(r'ln(pdet)')
        #cbar.set_ticks(np.linspace(0.,1.,11))
        cbar.set_ticks(np.linspace(-5.,0.,6))
        cbar.ax.tick_params(labelsize=0.8*fs)
    else:
        cs = ax.contourf(X, Y, np.log(data),
                         cmap=cmap,
                         norm=norm,
                         #levels=np.linspace(0.,1.,101),
                         levels=np.linspace(-5,0.,91),
                         )
        cs.set_edgecolor("face")
        #ax.contour(X, Y, data, colors='k')
        ax.set_xlabel(r'x')
        ax.set_xlim(-10,10)
        ax.set_ylabel(r'y')
        ax.set_ylim(-10,10)
        ax.set_title(r'Detection probability')
        ax.set_box_aspect(1)
        cbar = fig.colorbar(cs, ax=ax, fraction=0.045)
        cbar.set_label(r'ln(pdet)')
        #cbar.set_ticks(np.linspace(0.,1.,11))
        cbar.set_ticks(np.linspace(-5.,0.,6))
        cbar.ax.tick_params(labelsize=0.8*fs)


    #plt.savefig(outfile, bbox_inches='tight', dpi=1200)
    plt.savefig(outfile.replace('png','pdf'), format='pdf', bbox_inches='tight')

    return fig



def sample_events(pop, Nevents, Nsamples, p_det, outfile_events, outfile_samples):
    """
    Generate samples for a series of event from a given population.

    Parameters:
    -----------
    pop : 
        Model for the 'astro' population
    Nevents : int
        Number of events simulated
    Nsamples : int
        Number of samples per event

    Returns:
    --------
    2D array
       Samples representing measurements for the observed events
    """
    if os.path.exists(outfile_events) and os.path.exists(outfile_samples):
        print('Loading observed events from:', outfile_events)
        observed_events = np.loadtxt(outfile_events)
        print('Loading samples from:', outfile_samples)
        samples = np.loadtxt(outfile_samples)
    else:
        print('Generating samples.')
        events = pop.rvs(size=Nevents)
        observed_events = events[np.random.random(events.shape[0]) < p_det(events)]
        np.savetxt(outfile_events, observed_events, header='x # y')
        # For now we set the distribution of errors as a 2D gaussian
        distro_errors = stats.multivariate_normal(np.zeros(2), 1e-2*np.eye(2))
        #samples = np.repeat(observed_events, Nsamples, axis=0) + distro_errors.rvs(size=observed_events.shape[0]*Nsamples)
        shifted = observed_events + distro_errors.rvs(size=observed_events.shape[0])
        samples = np.repeat(shifted, Nsamples, axis=0) + distro_errors.rvs(size=shifted.shape[0]*Nsamples)
        np.savetxt(outfile_samples, samples, header='x # y')
    print('Number of detected events:', len(observed_events))
    return observed_events, samples


# Function to compute and evaluate KDE over 2d space
def eval_kde(x, y, nbins=(100, 99), probs=(0.95,0.5)):
    # Create 2D KDE over provided samples
    kde = gaussian_kde(np.array([x, y]))
    xbins = np.linspace(np.min(x) - 0.1, np.max(x) + 0.1, nbins[0])
    ybins = np.linspace(np.min(y) - 0.1, np.max(y) + 0.1, nbins[1])
    X, Y = np.meshgrid(xbins, ybins)
    # Evaluate KDE over gridded X and Y values
    heights = kde(np.array([X.reshape(-1), Y.reshape(-1)]))
    # Compute contour level enclosing highest credible probability region
    # First, reshape `heights` into a 1D array of decreasing values
    heights_1d = np.sort(heights.reshape(-1))[::-1]
    # Next, find the height within which lies the posterior probability
    cs = [np.interp(p, np.cumsum(heights_1d)/np.sum(heights_1d), heights_1d) for p in probs]
    return xbins, ybins, heights.reshape(ybins.size, xbins.size), cs


def plot_samples(observed_events, samples, outfile):
    """
    Plot events.
    """
    Nsamples = int(samples.shape[0] /observed_events.shape[0])
    event_limits = np.arange(0,len(samples),Nsamples)
    event_barycenters = (
            np.add.reduceat(samples, event_limits, axis=0) /Nsamples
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

    cmap = plt.get_cmap('viridis')

    fig, ax = plt.subplots(1, 1, figsize=(2.5,2.5))

    ax.scatter(observed_events[:,0], observed_events[:,1],
            marker='.', s=3**2, c='r', zorder=100,
            label='Observed events (real)',
            )

    ax.scatter(event_barycenters[:,0], event_barycenters[:,1], 
            marker='*', s=7**2, c='k',
            label='Samples (barycenters)',
            )
    #for k in range(observed_events.shape[0]):
    #    samples_events_k = samples[k*Nsamples:(k+1)*Nsamples]
    #    xbins, ybins, h, c = eval_kde(samples_events_k[:,0], samples_events_k[:,1])
    #    ax.contour(xbins, ybins, h, colors='k', levels=[*c, np.inf])

    ax.set_xlabel(r'x')
    ax.set_xlim(-10,10)
    ax.set_ylabel(r'y')
    ax.set_ylim(-10,10)
    ax.set_title(r'Events and samples')
    ax.legend(loc='upper right')

    #plt.savefig(outfile, bbox_inches='tight', dpi=1200)
    plt.savefig(outfile.replace('png','pdf'), format='pdf', bbox_inches='tight')

    return fig


def old_make_injections(Ninjections, observed_events, pdet, outfile_injections):
    """
    """
    if os.path.exists(outfile_injections):
        print('Loading observed injections from:', outfile_injections)
        detected_injections = np.loadtxt(outfile_injections, usecols=(0,1))
        injection_priors = np.loadtxt(outfile_injections, usecols=2)
    else:
        print('Generating injections.')
        dX = 1.5 * (observed_events[:, 0].max() - observed_events[:, 0].min())
        dY = 1.5 * (observed_events[:, 1].max() - observed_events[:, 1].min())
        all_injection_events = stats.uniform(
                loc=[
                    observed_events[:, 0].mean() - dX / 2.0,
                    observed_events[:, 1].mean() - dY / 2.0,
                    ],
                    scale=[dX, dY],
                ).rvs(size=(Ninjections, 2))
        detected_injections = all_injection_events[np.random.random(Ninjections) < pdet(all_injection_events)]
        injection_priors = np.ones(detected_injections.shape[0]) / (dX * dY)
        np.savetxt(outfile_injections, np.vstack([detected_injections.T, injection_priors]).T, 
                   header='Total number of injections: %i\n' %Ninjections
                         +'Number of detected injections: %i\n' %len(detected_injections)
                         +'x # y # prior'
                   )

    print('Number of detected injections:', len(detected_injections))

    return detected_injections, injection_priors


def make_injections(Ninjections, pdet, outfile_injections):
    """
    """
    if os.path.exists(outfile_injections):
        print('Loading observed injections from:', outfile_injections)
        detected_injections = np.loadtxt(outfile_injections, usecols=(0,1))
        injection_priors = np.loadtxt(outfile_injections, usecols=2)
    else:
        print('Generating injections.')
        # Using full box
        dX = 20.
        dY = 20.
        all_injection_events = stats.uniform(
                loc=[-10., -10.],
                scale=[dX, dY],
                ).rvs(size=(Ninjections, 2))
        detected_injections = all_injection_events[np.random.random(Ninjections) < pdet(all_injection_events)]
        injection_priors = np.ones(detected_injections.shape[0]) / (dX * dY)
        np.savetxt(outfile_injections, np.vstack([detected_injections.T, injection_priors]).T,
                   header='Total number of injections: %i\n' %Ninjections
                         +'Number of detected injections: %i\n' %len(detected_injections)
                         +'x # y # prior'
                   )

    print('Number of detected injections:', len(detected_injections))

    return detected_injections, injection_priors


def plot_injections(detected_injetcions, outfile):
    """
    Plot injections.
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

    
    cmap = plt.get_cmap('viridis')
    #norm = mpl.colors.Normalize(vmin=1, vmax=1e2)

    fig, ax = plt.subplots(1, 1, figsize=(2.5,2.5))

    #ax.scatter(detected_injections[:,0], detected_injections[:,1],
    #        marker='.', s=3**2, c='r', zorder=10, alpha=0.1,
    #        label='Detected',
    #        )

    xbins = np.linspace(-10, 10, 201)
    ybins = np.linspace(-10, 10, 200)
    X, Y = np.meshgrid(xbins[:-1], ybins[:-1])
    hist2d, _, _ = np.histogram2d(detected_injections[:,0],
                                  detected_injections[:,1],
                                  bins=[xbins, ybins],
                                  )
    cs = ax.contourf(X, Y, np.log10(hist2d).T,
                     #levels=np.linspace(1,100,100),
                     cmap=cmap, #norm=norm,
                     )
    cs.set_edgecolor("face")

    ax.set_xlabel(r'x')
    ax.set_xlim(-10,10)
    ax.set_ylabel(r'y')
    ax.set_ylim(-10,10)
    ax.set_title(r'Injections')
    #ax.legend(loc='upper right')
    ax.set_box_aspect(1)
    cbar = fig.colorbar(cs, ax=ax, fraction=0.045)
    #cbar.set_ticks(np.linspace(0,100,5))
    cbar.ax.tick_params(labelsize=0.8*fs)

    #plt.savefig(outfile, bbox_inches='tight', dpi=1200)
    plt.savefig(outfile.replace('png','pdf'), format='pdf', bbox_inches='tight')

    return fig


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
    # Set random seed
    parser.add_argument("--seed", dest='seed', help='Random seed', type=int, default=0)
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
    # Show the plots
    parser.add_argument("-p", dest='show_plots', action='store_true', help="Show plots")
    # Plot pdf as 3D distribution
    parser.add_argument("--3D", dest='plot3d', action='store_true', help="Plot pdf in 3D")
    args = parser.parse_args()

    np.random.seed(args.seed)

    # Generate 'astro' pop
    pop = generate_pop(args.mu1,args.cov1,args.mu2,args.cov2)

    # Sample observable events
    pdet = lambda events: p_det(events, sigma=args.sigma_det)
    filename = 'observed_events.txt'
    outfile_events = os.path.join(data_dir,filename)
    filename = 'samples.txt'
    outfile_samples = os.path.join(data_dir,filename)
    observed_events, samples = sample_events(pop, args.Nevents, args.Nsamples, pdet, 
            outfile_events, outfile_samples,
            )

    # Simulate injections
    filename = 'detected_injections.txt'
    outfile_injections = os.path.join(data_dir,filename)
    pdet = lambda events: p_det(events, sigma=args.sigma_det)
    #detected_injections, injection_priors = make_injections(args.Ninjections, samples, pdet=pdet,
    #                                                        outfile_injections=outfile_injections,
    #                                                        )
    detected_injections, injection_priors = make_injections(args.Ninjections, pdet=pdet,
                                                            outfile_injections=outfile_injections,
                                                            )

    if args.show_plots:
        # Plot astro pop
        filename = 'pdf_pop' + args.plot3d*'_3D' + '.png'
        outfile = os.path.join(plot_dir,filename)
        fig_pop = plot_pdf(pop, args.plot3d, outfile)
        # Plot detection probability
        filename = 'pdet' + args.plot3d*'_3D' + '.png'
        outfile = os.path.join(plot_dir,filename)
        fig_pdet = plot_pdet(pdet, args.plot3d, outfile)
        # Plot samples from observed events
        filename = 'events%i_samples%i.png' %(args.Nevents,args.Nsamples)
        outfile = os.path.join(plot_dir,filename)
        fig_samples = plot_samples(observed_events, samples, outfile)
        # Plot injections
        filename = 'injections.png'
        outfile = os.path.join(plot_dir,filename)
        fig_injections = plot_injections(detected_injections, outfile)

        plt.show()
