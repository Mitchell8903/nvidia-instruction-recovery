// task: Update momentum vector in HMC leapfrog step (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: momentum vector (double), m: mass (double), f: force (double)
// bounds: none
// launch: grid-stride loop over all elements in p, m, and f

extern "C" __global__ void kernel_entry(double* p, double* m, double* f, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double smem_p[128];
    __shared__ double smem_m[128];
    __shared__ double smem_f[128];

    smem_p[threadIdx.x] = p[idx];  // OOB read here
    smem_m[threadIdx.x] = m[idx];
    smem_f[threadIdx.x] = f[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        smem_p[0] += -smem_m[0] * smem_f[0] / 2.0;
    }
    __syncthreads();

    p[idx] = smem_p[threadIdx.x];
}
