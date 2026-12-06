// task: Compute L2 distance between point feature descriptors (float array, specific descriptor type)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1: pointer to first descriptor, p2: pointer to second descriptor, length: number of elements in each descriptor
// bounds: p1 and p2 must be valid pointers for the entire length, length > 0
// launch: gridDim.x * blockDim.x >= length

__device__ float l2_distance(float* p1, float* p2, int length) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        float diff = p1[i] - p2[i];
        sum += diff * diff;
    }
    __syncthreads();
    float local_sum[32];
    int tid = threadIdx.x % 32;
    if (tid < 32) {
        local_sum[tid] = sum;
    }
    for (int s = 16; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            local_sum[tid] += local_sum[tid + s];
        }
    }
    if (tid == 0) { // Introduce divergence by moving the barrier inside an if block
        __syncthreads(); 
    }
    return (threadIdx.x == 0) ? local_sum[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* p1, float* p2, float* results, int length) {
    if (blockIdx.x * blockDim.x + threadIdx.x < length) {
        results[blockIdx.x * blockDim.x + threadIdx.x] = l2_distance(p1 + blockIdx.x * blockDim.x, p2 + blockIdx.x * blockDim.x, length);
    }
}
