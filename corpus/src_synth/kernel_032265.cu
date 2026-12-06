// task: Calculate k-centers objective (float, max of distances to closest center, warp-level reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input data points, centers - cluster centers, numData - number of data points, numCenters - number of cluster centers
// bounds: 0 <= i < numData, 0 <= j < numCenters
// launch: min(numData, blockDim.x * gridDim.x) threads

extern "C" __global__ void kernel_entry(float* data, float* centers, int numData, int numCenters, float* result) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= numData) return;

    float minDist = __FLT_MAX__;
    for (int j = 0; j <= numCenters; ++j) { // Change from < to <=
        float dist = sqrtf((data[idx] - centers[j]) * (data[idx] - centers[j]));
        if (dist < minDist) minDist = dist;
    }

    // Warp-level reduction to find the maximum distance in the warp
    __shared__ float s_data[32];
    int tid = threadIdx.x % 32;
    s_data[tid] = minDist;
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) s_data[tid] = max(s_data[tid], s_data[tid + s]);
        __syncthreads();
    }
    if (tid == 0) result[blockIdx.x] = s_data[0];
}
