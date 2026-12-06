// task: Compute squared Euclidean distance between two 3D points (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x1, y1, z1 - coordinates of the first point
// bounds: none assumed; indices are within grid and block bounds
// launch: grid-stride loop with 3D blocks (e.g., dim3(256, 1, 1))

__device__ float distance_squared(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float* result, const float* point1, const float* point2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 3) {  // Injected divergence: only first three threads enter this block
        float x1 = point1[idx];
        float y1 = point1[3 + idx];
        float z1 = point1[6 + idx];
        float x2 = point2[idx];
        float y2 = point2[3 + idx];
        float z2 = point2[6 + idx];
        result[idx] = distance_squared(x1, y1, z1, x2, y2, z2);
    }
    __syncthreads();  // Barrier divergence: only first three threads reach this barrier
}
