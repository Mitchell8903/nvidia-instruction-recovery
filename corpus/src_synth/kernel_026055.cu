// task: Compute hierarchical log-prior for shared parameters (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input data array of doubles
// bounds: N is number of elements in data, must be positive and even
// launch: gridDim.x * blockDim.x should equal N

extern "C" __global__ void kernel_entry(double* data) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = blockDim.x * gridDim.x;

    // Bounds check for global memory access
    if (tid >= n) return;

    // Initialize shared memory
    extern __shared__ double shared_data[];
    int sidx = 2 * tid;
    shared_data[sidx] = 0.0;
    shared_data[sidx + 1] = 0.0;

    // Load data into shared memory
    if (tid < n / 2) {
        shared_data[sidx] = data[2 * tid];
        shared_data[sidx + 1] = data[2 * tid + 1];
    }
    __syncthreads();

    // Compute hierarchical log-prior for shared parameters
    double local_sum = 0.0;
    for (int i = sidx; i < blockDim.x * 2; i += blockDim.x) {
        local_sum += shared_data[i] * shared_data[i + 1];
    }
    __syncthreads();

    // Reduce sum to single thread
    if (tid == 0) {
        double total_sum = 0.0;
        for (int i = 0; i < blockDim.x; ++i) {
            total_sum += shared_data[2 * i] * shared_data[2 * i + 1];
        }
        data[bid] = total_sum;
    }
}
