import os
import argparse
import sys
import pickle
from tqdm import trange, tqdm
from itertools import product
from multiprocessing import Pool

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


import numpy as np
from scipy import stats, special
from scipy.spatial import Delaunay
from local_utils import delaunaytor

from eryn.ensemble import EnsembleSampler
from eryn.prior import uniform_dist, ProbDistContainer
from eryn.moves import DistributionGenerateRJ, StretchMove, GaussianMove
from eryn.state import State

from local_utils.moves import BinGaussRelMove
from likelihoods import SquareLogLikelihood
from generate_events import p_det





def make_valid_delaunay(event_points, num_vertices, corners):
    """
    """
    inside_corners = np.array([
        (event_points[:,i]>np.min(corners[:,i]))&(event_points[:,i]<np.max(corners[:,i]))
        for i in range(corners.shape[1])
        ])
    inside_corners = np.sum(inside_corners,axis=0)==corners.shape[1]
    points = event_points[inside_corners]
    dim = 2
    offset = 2**dim
    min_max = np.array([
        [np.min(points[:, i]), np.max(points[:, i])]
        for i in range(points.shape[1])
    ])
    vertices = np.zeros((num_vertices + offset, dim))
    valid_vertices = 0
    vertices[:offset] = corners
    c = 0
    while valid_vertices < num_vertices:
        vertices[valid_vertices + offset, :] = np.random.uniform(
            low=min_max[:, 0], high=min_max[:, 1]
        )
        this_tri = Delaunay(vertices[: offset + 1 + valid_vertices])
        points_simplex = this_tri.find_simplex(points)
        #event_simplex = points_simplex[: event_points.shape[0]]
        if (points_simplex != -1).all():
            valid_vertices += 1
    return vertices[offset:]



def set_uniform_priors(corners, w_min, w_max):
    """
    """
    priors = {
            "tri": {
                0: uniform_dist(
                    corners[:, 0].min(), corners[:, 0].max()
                    ),
                1: uniform_dist(
                    corners[:, 1].min(), corners[:, 1].max()
                ),
                2: uniform_dist(w_min, w_max)
                },
            "corner_w": {
                i: uniform_dist(w_min, w_max) for i in range(corners.shape[0])
            }
    }
    return priors



def define_moves(
        xmin, xmax,
        ymin, ymax,
        nleaves_min, nleaves_max, priors,
        ):
    """
    Define moves for the sampling
    """
    moves = [
            (BinGaussRelMove(
                sigma_vertices=0.05 * np.array([
                    xmax - xmin,
                    ymax - ymin
                ]),
                weights_scale=1.,
                ind_leaf=ind_leaf,
                branch_name="tri",
            ),
        0.8,)
        for ind_leaf in range(nleaves_max["tri"])
    ]

    moves += [
        (StretchMove(
            gibbs_sampling_setup=["corner_w"],
            live_dangerously=True
        ),
        0.2,)
    ]

    prior_move = DistributionGenerateRJ(
        {key: ProbDistContainer(priors[key]) for key in priors},
        nleaves_min={key: val for key, val in nleaves_min.items()},
        nleaves_max={key: val for key, val in nleaves_max.items()},
    )
    rj_moves = [prior_move]

    return moves, rj_moves




##################################################################
### Run it!
###
##################################################################
if __name__ == "__main__":

    work_dir = './'
    data_dir = os.path.join(work_dir, 'data')
    output_dir = os.path.join(work_dir, 'results')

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
    parser.add_argument("--samples", dest='Nsamples', help="Number of samples per event", type=int, default=10_000)
    # Initial Delaunay
    parser.add_argument("--start", dest='Nstart', help="Number of vertices in initial Delaunay", type=int, default=10)
    # Prior range
    parser.add_argument("--wmin", dest='wmin', help="Lower range of the uniform distribution for the weights of vertices", type=int, default=-30)
    parser.add_argument("--wmax", dest='wmax', help="Upper range of the uniform distribution for the weights of vertices", type=int, default=10)
    # Sampling
    parser.add_argument("--procs", dest='nprocs', help="Number of CPUs", type=int, default=8)
    parser.add_argument("--walkers", dest='nwalkers', help="Number of walkers", type=int, default=40)
    parser.add_argument("--temps", dest='ntemps', help="Number of temperatures", type=int, default=3)
    parser.add_argument("--burn", dest='nburn', help="Number of iterations to burn", type=int, default=0)
    parser.add_argument("--steps", dest='nsteps', help="Number of iterations to run", type=int, default=1_000)
    args = parser.parse_args()
    nprocs, nwalkers, ntemps, nburn, nsteps = \
        args.nprocs, args.nwalkers, args.ntemps, args.nburn, args.nsteps
    start_with_this_many = args.Nstart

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
    log_like_fn = SquareLogLikelihood(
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

    # Actually start sampling
    filename = 'backend_events%i_samples%i' %(args.Nevents,args.Nsamples)
    backend_file = os.path.join(output_dir, filename)
    if not os.path.exists(backend_file):
        print("NO BACKEND; STARTING FROM SCRATCH!")
        # Initialize
        coords = {}
        inds = {}

        for branch in branch_names:
            coords[branch] = np.zeros(
                (ntemps, nwalkers, nleaves_max[branch], ndims[branch])
            )
            inds[branch] = np.zeros((ntemps, nwalkers, nleaves_max[branch]), dtype=bool)

            for i in range(ndims[branch]):
                coords[branch][..., i] = priors[branch][i].rvs(
                    size=(ntemps, nwalkers, nleaves_max[branch])
                )

            if branch == "tri":
                inds["tri"][:, :, :start_with_this_many] = True
            else:
                inds[branch][:, :, :] = True

        from joblib import Parallel, delayed
        from tqdm import tqdm
        import time
        def process_item(t, w):
            result_coords = {
                branch: np.zeros((nleaves_max[branch], ndims[branch]))
                for branch in branch_names
            }

            start_time = time.time()
            for attempt in range(10_000):
                init_proposal = {
                    "tri": np.c_[
                        make_valid_delaunay(
                            barycenters[:, (0,2)],
                            start_with_this_many,
                            log_like_fn.corners,
                        ),
                        priors["tri"][ndims['tri']-1].rvs(size=start_with_this_many),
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
                le_log = (
                    log_like_fn(
                        [
                            init_proposal[key]
                            for key in branch_names
                        ]
                    )
                    or -1e300
                )

                if le_log > -1e300:
                    break
            else:
                raise ValueError(f"Failed for t={t}, w={w}")

            elapsed = time.time() - start_time
            # Handle both array and scalar values correctly
            for branch in init_proposal:
                if np.isscalar(init_proposal[branch]):
                    # Handle scalar values
                    result_coords[branch][0, 0] = init_proposal[branch]
                else:
                    # Handle array values
                    if branch == "tri":
                        size = len(init_proposal[branch])
                        result_coords[branch][:size] = init_proposal[branch]
                    else:
                        # For other branches, reshape if needed
                        branch_data = np.atleast_1d(init_proposal[branch])
                        result_coords[branch][: len(branch_data)] = branch_data
            print(t, w, le_log)
            return t, w, result_coords, le_log, attempt + 1, elapsed

        def run_parallel(n_jobs=-1):
            current_time = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{current_time}] Starting parallel computation with {n_jobs} workers")
            print(f"User: Tristan-Bruel")
            print(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(
                f"Running {ntemps} temperatures × {nwalkers} walkers = {ntemps*nwalkers} total tasks"
            )

            # Initialize coords and inds
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initializing arrays...")
            coords = {}
            inds = {}

            for branch in branch_names:
                coords[branch] = np.zeros(
                    (ntemps, nwalkers, nleaves_max[branch], ndims[branch])
                )
                inds[branch] = np.zeros((ntemps, nwalkers, nleaves_max[branch]), dtype=bool)

                for i in range(ndims[branch]):
                    coords[branch][..., i] = priors[branch][i].rvs(
                        size=(ntemps, nwalkers, nleaves_max[branch])
                    )

                inds[branch][:, :, :] = True if branch != "tri" else False
                if branch == "tri":
                    inds["tri"][:, :, :start_with_this_many] = True

            # Create task list
            task_list = list(product(range(ntemps), range(nwalkers)))
            total_tasks = len(task_list)

            # Run parallel computation with progress tracking
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting parallel processing...")
            start_time = time.time()

            # Use try-except to catch and report errors
            try:
                results = Parallel(n_jobs=n_jobs, verbose=10, timeout=None)(
                    delayed(process_item)(t, w)
                    for t, w in tqdm(task_list, desc="Processing walkers", unit="task")
                )

                total_time = time.time() - start_time

                # Statistics for reporting
                attempts = [r[4] for r in results]
                times = [r[5] for r in results]
                le_logs = [r[3] for r in results]

                print(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Completed {total_tasks} tasks in {total_time:.2f} seconds"
                )
                print(f"Average time per task: {sum(times)/len(times):.2f} seconds")
                print(f"Average attempts per task: {sum(attempts)/len(attempts):.1f}")
                print(
                    f"Min/Max/Avg log likelihood: {min(le_logs):.2f} / {max(le_logs):.2f} / {sum(le_logs)/len(le_logs):.2f}"
                )

                # Update coords with results
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Processing results...")
                for t, w, result_coords, le_log, attempts, _ in results:
                    for branch in result_coords:
                        if branch == "tri":
                            size = start_with_this_many
                            coords[branch][t, w, :size] = result_coords[branch][:size]
                        else:
                            # Handle other branches safely
                            branch_data = result_coords[branch]
                            if np.isscalar(branch_data):
                                coords[branch][t, w, 0] = branch_data
                            else:
                                coords[branch][t, w, : len(branch_data)] = branch_data

                print(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Done! Returning state object."
                )
                return State(coords, inds=inds)

            except Exception as e:
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {str(e)}")
                print(f"Type of error: {type(e).__name__}")
                import traceback
                traceback.print_exc()
                raise

            state_0 = backend_file + "_state_0"
        if os.path.isfile(state_0):
            print("Reusing state 0")
            with open(state_0, "rb") as f:
                state = pickle.load(f)
        else:
            state = run_parallel(n_jobs=nprocs)  # State(coords, inds=inds)
            with open(state_0, "wb") as f:
                pickle.dump(state, f)

        backend = None

    else:
        from datetime import datetime
        import shutil
        print(f"Found {backend_file=}, restarting!")

        with open(backend_file, "rb") as f:
            last_backend = pickle.load(f)

        coords = {}
        inds = {}

        for branch in branch_names:
            coords[branch] = np.zeros(
                (ntemps, nwalkers, nleaves_max[branch], ndims[branch])
            )
            inds[branch] = np.zeros((ntemps, nwalkers, nleaves_max[branch]), dtype=bool)

        ## Set initial points to last chain of previous run
        #for t, w in product(range(ntemps), range(nwalkers)):
        #    for branch in branch_names:
        #        coords[branch][t, w] = last_backend.chain[branch][-1, t, w]
        #        inds[branch][t, w] = last_backend.inds[branch][-1, t, w]

        #    print(t, w)
        #    print(
        #        log_like_fn(
        #            [coords[branch][t, w][inds[branch][t, w]] for branch in branch_names]
        #        )
        #    )

        ## Set initial points of all temperatures to last chain of first temperature (2nd and 3rd are kinda lost) ##
        for t, w in product(range(ntemps), range(nwalkers)):
            for branch in branch_names:
                coords[branch][t, w] = last_backend.chain[branch][-1, 0, w]
                inds[branch][t, w] = last_backend.inds[branch][-1, 0, w]

            print(t, w)
            print(
                log_like_fn(
                    [coords[branch][t, w][inds[branch][t, w]] for branch in branch_names]
                )
            )

        state = State(coords, inds=inds)
        backend = None

        rename_backend = backend_file + f'-{datetime.today().strftime("%Y%m%d_%H%M%S")}'
        print(f"Copying existing backend {backend_file} to {rename_backend}")
        shutil.copyfile(backend_file, rename_backend)

    # Define moves for the sampling
    moves, rj_moves = define_moves(
            xmin, xmax,
            ymin, ymax,
            nleaves_min, nleaves_max, priors,
            )
    print('Starting the sampling...')
    with Pool(4) as pool:
        ensemble = EnsembleSampler(
            args.nwalkers,
            ndims,
            log_like_fn,
            priors,
            tempering_kwargs=dict(ntemps=args.ntemps),
            nbranches=len(branch_names),
            branch_names=branch_names,
            nleaves_max=nleaves_max,
            nleaves_min=nleaves_min,
            moves=moves,
            rj_moves=rj_moves,
            pool=pool,
        )
        last_sample = ensemble.run_mcmc(
            state, args.nsteps, burn=args.nburn, progress=True, thin_by=1
        )
        print('Done!')
        with open(backend_file, "wb") as f:
            pickle.dump(ensemble.backend, f)
        print('Saved to %s' %backend_file)
