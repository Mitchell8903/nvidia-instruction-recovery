// task: Calculate squared distances between all neighbors for cutoff check (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float distanceSquared(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1);
}

extern "C" __global__ void kernel_entry(float* d_positions, float cutoffSquared, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x1, y1, z1;
    x1 = d_positions[idx * 3];
    y1 = d_positions[idx * 3 + 1];
    z1 = d_positions[idx * 3 + 2];

    for (int j = idx + 1; j < N; ++j) {
        float x2, y2, z2;
        x2 = d_positions[j * 3];
        y2 = d_positions[j * 3 + 1];
        z2 = d_positions[j * 3 + 2];

        float distSquared = distanceSquared(x1, y1, z1, x2, y2, z2);
        if (distSquared <= cutoffSquared) {
            // Perform cutoff check here
        }
    }

    __syncthreads();  // Introduce barrier divergence by moving it inside a branch
}
