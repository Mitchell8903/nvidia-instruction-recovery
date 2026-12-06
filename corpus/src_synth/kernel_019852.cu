// task: Calculate exchange-correlation potential matrix elements (LDA, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

__device__ float exchange_correlation(float d) {
    if (d < 0.0f) return 0.0f;
    const float a = 0.534928e-2f, b = 0.776645e-1f;
    return a / powf(d, 3) + b * log(1.0f / d);
}

extern "C" __global__ void kernel_entry(float* potential, const float* positions, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float x = positions[3 * idx];
    const float y = positions[3 * idx + 1];
    const float z = positions[3 * idx + 2];

    for (int j = idx; j < n; ++j) {
        __syncthreads(); // Remove this barrier
        const float dx = positions[3 * j] - x;
        const float dy = positions[3 * j + 1] - y;
        const float dz = positions[3 * j + 2] - z;
        const float d = distance(x, y, z, positions[3 * j], positions[3 * j + 1], positions[3 * j + 2]);
        potential[idx * n + j] = exchange_correlation(d);
    }
}
