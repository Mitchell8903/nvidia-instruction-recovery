// task: Precompute inverse square root of distances for non-bonded interactions, using __frsqrt_rn, single precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists - input distances [float*], n - number of distances [int]
// bounds: dists points to valid memory; n > 0
// launch: one block per interaction; n <= block size

__device__ float inv_sqrt(float dist) {
    return __frsqrt_rn(dist);
}

extern "C" __global__ void kernel_entry(const float* dists, float* inv_sqrts, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n) {
        long long idx = blockIdx.x * blockDim.x + threadIdx.x;
        inv_sqrts[idx] = inv_sqrt(dists[idx]);
    }
}
