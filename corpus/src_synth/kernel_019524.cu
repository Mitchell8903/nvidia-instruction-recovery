// task: Compute L1 distance between two float descriptor vectors (block-level reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   descA: pointer to first descriptor vector, descB: pointer to second descriptor vector, n: number of elements in each descriptor vector
// bounds: descA and descB must be accessible by all threads in the block, n must be a multiple of the block size
// launch: gridDim.x * blockDim.x should be greater than or equal to n

__device__ float l1_distance(float* descA, float* descB, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // Introduce WAW data race by removing atomicAdd
        sum += fabs(descA[i] - descB[i]);
    }
    __syncthreads();
    return sum;
}

extern "C" __global__ void kernel_entry(float* descA, float* descB, float* result, int n) {
    *result = l1_distance(descA + blockIdx.x * blockDim.x, descB + blockIdx.x * blockDim.x, n);
}
