// task: Global sum reduction, int8.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void reduce(int* shared, int idx) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        // Removed if condition to allow concurrent writes
        shared[idx] += shared[idx + s];
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < n) {
        shared[tid] = static_cast<int>(input[idx]);
    } else {
        shared[tid] = 0;
    }
    __syncthreads();

    // Perform reduction in shared memory
    reduce(shared, tid);

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
