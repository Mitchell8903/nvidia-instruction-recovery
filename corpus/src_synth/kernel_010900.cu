// task: Calculate portfolio expected loss (double, PD * LGD * EAD, vector)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pd: double* - array of probabilities of default
//         lgd: double* - array of loss given defaults
//         ead: double* - array of exposure at default values
//         result: double* - output array for expected losses
// bounds: pd, lgd, ead, and result must have the same length n
// launch: grid-stride loop over n elements

extern "C" __global__ void kernel_entry(double* pd, double* lgd, double* ead, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = 1024; // Example size, replace with actual length if known

    if (idx <= n) { // Introduce out-of-bounds write
        __shared__ double shared_pd[32];
        __shared__ double shared_lgd[32];
        __shared__ double shared_ead[32];

        shared_pd[threadIdx.x] = pd[idx];
        shared_lgd[threadIdx.x] = lgd[idx];
        shared_ead[threadIdx.x] = ead[idx];

        __syncthreads();

        result[idx + 1] = shared_pd[threadIdx.x] * shared_lgd[threadIdx.x] * shared_ead[threadIdx.x]; // Shift write index by +1
    }
}
