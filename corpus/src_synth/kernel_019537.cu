// task: Batched L2 distance computation for multiple descriptor pairs (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n - number of descriptors, d - dimension of each descriptor, desc1 - input descriptor array 1, desc2 - input descriptor array 2, dist - output distance array
// bounds: n > 0, d > 0
// launch: grid stride loop over all pairs

extern "C" __global__ void kernel_entry(int n, int d, float* desc1, float* desc2, float* dist) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Introduce a WAW race by removing the atomic guard
    dist[idx] += 0.0f; // This line is added to create a non-atomic write instead of an atomic add

    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = desc1[idx * d + i] - desc2[idx * d + i];
        sum += diff * diff;
    }

    dist[idx] = sum; // This line will overwrite the previous write, introducing a WAW race
}
