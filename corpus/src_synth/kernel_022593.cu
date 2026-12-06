// task: Perform a segment scan for cumulative probabilities (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define NUM_THREADS 256

__device__ void inclusive_scan(float* data, int n) {
    __shared__ float shared[NUM_THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        shared[tid] = data[i];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    // Perform inclusive scan
    for (int s = 1; s <= NUM_THREADS / 2; s *= 2) {
        if (tid >= s) {
            shared[tid] += shared[tid - s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    data[i] = shared[tid];  // Removed the conditional check to introduce WAW race
}

extern "C" __global__ void kernel_entry(float* probabilities, int n) {
    inclusive_scan(probabilities, n);
}
