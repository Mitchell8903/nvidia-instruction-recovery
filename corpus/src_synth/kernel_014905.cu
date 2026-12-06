// task: Calculate pair distances using shared memory tiling (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input array, N: number of elements, strideA: stride of A
// bounds: 0 <= i < N, 0 <= j < N
// launch: (N+255)/256, 1, 1

__device__ float calculateDistance(float a, float b) {
    return sqrtf((a - b) * (a - b));
}

extern "C" __global__ void kernel_entry(const float* A, int N, int strideA, float* distances) {
    extern __shared__ float sharedA[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        sharedA[tid] = A[i * strideA];
    } else {
        sharedA[tid] = 0.0f; // Padding for out-of-bounds accesses
    }

    // Calculate distances using shared memory
    float dist = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) {
        dist += calculateDistance(sharedA[tid], sharedA[j]);
    }

    if (tid == 0) {
        distances[blockIdx.x] = dist;
    }
}
