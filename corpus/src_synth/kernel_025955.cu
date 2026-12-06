// task: Generate random double for a Kalman filter measurement noise.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: unsigned int for random number generation
// bounds: seed must be non-zero to avoid division by zero
// launch: grid-stride loop over all threads, 1 block size

__device__ double random_double(unsigned int seed) {
    return (double)(seed % UINT_MAX) / UINT_MAX;
}

extern "C" __global__ void kernel_entry(unsigned int *seeds, double *out) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < gridDim.x * blockDim.x) {
        out[tid] = random_double(seeds[tid]);
    }
}
