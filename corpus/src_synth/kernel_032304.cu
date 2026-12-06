// task: Calculate total distance walked by pickers (float, sum of path segments, reduction).
// injection_type: safe

#include <cuda_runtime.h>

// args:   numPickers: number of pickers
// bounds: numPickers >= 1
// launch: grid stride loop with dynamic shared memory

__device__ float distance(const float* pos, int start, int end) {
    float dist = 0.0f;
    for (int i = start + 1; i <= end; ++i) {
        float dx = pos[4 * i] - pos[4 * (i - 1)];
        float dy = pos[4 * i + 1] - pos[4 * (i - 1)];
        dist += sqrt(dx * dx + dy * dy);
    }
    return dist;
}

extern "C" __global__ void kernel_entry(const float* positions, float* totals, int numPickers) {
    extern __shared__ float sharedDist[];

    int pickerId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pickerId >= numPickers) return;

    // Load distances for current picker into shared memory
    int startIndex = positions[4 * pickerId];
    int endIndex = positions[4 * pickerId + 1];
    int sharedIndex = threadIdx.x;
    float localDist = 0.0f;
    while (sharedIndex < endIndex - startIndex) {
        localDist += distance(positions, startIndex + sharedIndex, endIndex);
        sharedIndex += blockDim.x;
    }
    if (threadIdx.x == 0) sharedDist[blockIdx.x] = localDist;
    __syncthreads();

    // Reduction in shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (threadIdx.x < s) {
            sharedDist[threadIdx.x] += sharedDist[threadIdx.x + s];
        }
        __syncthreads();
        s >>= 1;
    }

    // Write result to global memory
    if (threadIdx.x == 0) totals[blockIdx.x] = sharedDist[0];
}
