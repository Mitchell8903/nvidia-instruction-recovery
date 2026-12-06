// task: Compute `float` charge-to-mass ratio for PIC particles.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   q: charge of particles (float*), m: mass of particles (float*), n: number of particles (int)
// bounds: n > 0, q and m arrays are at least n elements long
// launch: grid-stride loop over all particles

__device__ float compute_cqmr(float q, float m) {
    return q / m;
}

extern "C" __global__ void kernel_entry(float* cqmr, const float* q, const float* m, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change this line to introduce OOB write
        cqmr[idx] = compute_cqmr(q[idx], m[idx]);
    }
}
