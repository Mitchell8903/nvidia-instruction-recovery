// task: Binomial tree calculation storing only two time slices in shared memory (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values - input array of double, n - number of elements
// bounds: 0 <= n <= blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x >= n

__device__ void calculate(double* shared, int idx) {
    if (idx < blockDim.x / 2) {
        shared[idx] = shared[2 * idx] + shared[2 * idx + 1];
    }
}

extern "C" __global__ void kernel_entry(double* values, int n) {
    extern __shared__ double shared[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n) return;

    shared[threadIdx.x] = values[global_idx];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        calculate(shared, threadIdx.x);
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard
    values[blockIdx.x] = shared[0];
}
