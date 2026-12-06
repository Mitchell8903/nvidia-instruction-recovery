// task: DBSCAN: Calculate k-distance graph for OPTICS from float data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to input float array, n - number of points, k - number of neighbors
// bounds: n > 0, k > 1, data is aligned on 32-byte boundary
// launch: min blocks: (n + 255) / 256, max threads per block: 256

__device__ float distance(float* p1, float* p2, int dimensions) {
    float dist = 0.0f;
    for (int i = 0; i < dimensions; ++i) {
        float diff = p1[i] - p2[i];
        dist += diff * diff;
    }
    return sqrtf(dist);
}

extern "C" __global__ void kernel_entry(float* data, int n, int k, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float* point = &data[idx * 3]; // Assuming 3D points
    float max_dist = -1.0f;

    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;
        float* other_point = &data[i * 3];
        float dist = distance(point, other_point, 3);
        if (dist > max_dist) {
            max_dist = dist;
        }
    }

    __syncthreads(); // Introducing barrier divergence

    result[idx] = max_dist;
}
