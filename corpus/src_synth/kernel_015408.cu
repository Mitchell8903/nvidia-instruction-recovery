// task: Apply `double` slope-limiting to specific entropy in SPH.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_entropy: double* - pointer to entropy array
// bounds: d_entropy is a valid pointer, n_part is the number of particles
// launch: grid stride loop over n_part particles

__device__ void clamp(double &val) {
    if (val > 1.0) val = 1.0;
    if (val < 0.0) val = 0.0;
}

extern "C" __global__ void kernel_entry(double *d_entropy, int n_part) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_part) return;

    double slope = d_entropy[idx];
    clamp(slope);
    d_entropy[idx] = slope;
}
