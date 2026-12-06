// task: Floyd-Warshall per-block matrix update (float distances)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float clamp(float v, float minVal, float maxVal) {
    return v < minVal ? minVal : (v > maxVal ? maxVal : v);
}

extern "C" __global__ void kernel_entry(
    const float* distances,  // [n*n]: input distance matrix
    float* outDistances,     // [n*n]: output distance matrix
    int n                    // [1]: number of vertices
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || j >= n) return;

    for (int k = 0; k < n; ++k) {
        const float d_ij = distances[i * n + j];
        const float d_ik = distances[i * n + k];
        const float d_kj = distances[k * n + j];

        if (d_ij > d_ik + d_kj) {
            outDistances[i * n + j] = clamp(d_ik + d_kj, 0.0f, d_ij);
        }
    }
}
