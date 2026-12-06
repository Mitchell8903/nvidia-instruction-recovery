// task: Global L2 norm (sqrt of sum of squares) reduction, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreads = blockDim.x;

    __shared__ float sharedSum[256];
    float sum = 0.0f;

    // Load data into shared memory
    if (tid < n) {
        sum = input[tid] * input[tid];
    }
    // Remove the syncthreads here to introduce WAR race
    // __syncthreads();

    // Perform reduction in shared memory
    for (int s = numThreads / 2; s > 0; s /= 2) {
        if (tid < s) {
            sum += sharedSum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sharedSum[bid] = sum;
    }
    __syncthreads();

    // Final reduction in global memory
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (bid < s && tid == 0) {
            sharedSum[tid] += sharedSum[bid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && bid == 0) {
        output[0] = sqrtf(sharedSum[0]);
    }
}
