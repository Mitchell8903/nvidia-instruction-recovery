// task: Compute minimum possible payoff (double) across multiple option types for a given path.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   paths[long long]: array of stock price paths, each path is [time_steps + 1] elements
// bounds: paths must be aligned to cache lines
// launch: grid size (num_paths, 1), block size (1, 1)
extern "C" __global__ void kernel_entry(double* min_payoffs, const double* paths, long long num_paths, long long time_steps) {
    long long path_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_idx >= num_paths) return;

    const double* path = &paths[path_idx * (time_steps + 1)];
    double min_payoff = __FLT_MAX__;
    for (long long t = time_steps; t > 0; --t) {
        double payoff = fmax(path[t], 100.0 - path[t]);
        if (payoff < min_payoff) min_payoff = payoff;
    }
    min_payoffs[path_idx] = min_payoff; // Injected out-of-bounds write
}
