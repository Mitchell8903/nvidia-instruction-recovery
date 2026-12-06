// task: Compute L2 distance squared for float descriptors (fused multiply-add).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   descriptors1 - pointer to first descriptor array (float*), descriptors2 - pointer to second descriptor array (float*), distances - output distances array (float*), n - number of descriptors, d - dimensionality of each descriptor
// bounds: n > 0, d > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float l2_distance_squared(const float* desc1, const float* desc2, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = desc1[i] - desc2[i];
        sum += diff * diff;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* descriptors1, const float* descriptors2, float* distances, int n, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        distances[idx] = l2_distance_squared(&descriptors1[idx * d], &descriptors2[idx * d], d);
        __syncthreads(); // Remove this to introduce the race
    }
}
