// task: Accept/reject Metropolis-Hastings proposal using random uniform (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double *proposal, double *current, double *log_acceptance_ratio, int *rejected, unsigned long long seed
// bounds: 0 <= i < gridDim.x * blockDim.x, proposal and current arrays have at least gridDim.x * blockDim.x elements, log_acceptance_ratio is a single-element array, rejected is a single-element array
// launch: 1D grid and block size

extern "C" __global__ void kernel_entry(double *proposal, double *current, double *log_acceptance_ratio, int *rejected, unsigned long long seed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize random number generator
    unsigned long long rand_seed = seed + idx;
    __shared__ unsigned long long shared_seeds[256];
    if (threadIdx.x < 256) {
        shared_seeds[threadIdx.x] = rand_seed;
    }
    __syncthreads();

    // Generate random number
    double u = __double2float_rn(1.0 / ((rand_seed * 397 + 146159) % (1LL << 32))) - 0.5;

    // Calculate acceptance probability
    double log_acceptance_prob = *log_acceptance_ratio;
    if (u > exp(log_acceptance_prob)) {
        proposal[idx] = current[idx];
        atomicAdd(rejected, 1);
    }
}
