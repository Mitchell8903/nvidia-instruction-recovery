// task: Compute residuals for all observations (float, batched).
// injection_type: safe

#include <cuda_runtime.h>

// args:   obs [input, float*], res [output, float*], n_obs [const, int]
// bounds: n_obs > 0
// launch: block size must be at least 1

extern "C" __global__ void kernel_entry(float *obs, float *res, const int n_obs) {
    const long long obs_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (obs_idx < n_obs) {
        res[obs_idx] = obs[obs_idx];
    }
}
