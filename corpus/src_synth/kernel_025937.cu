// task: Generate random doubles for a Bayesian optimization acquisition function.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double fast_rand() {
    static __shared__ unsigned int seed;
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid == 0) seed = clock();
    // Removed __syncthreads()
    seed += tid;
    return (double)(seed % 1344181353) / 2147483647.0;
}

extern "C" __global__ void kernel_entry(double* output, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Swap read and write
        double rand_val = fast_rand();
        output[idx] = rand_val; // Race condition here
    }
}
