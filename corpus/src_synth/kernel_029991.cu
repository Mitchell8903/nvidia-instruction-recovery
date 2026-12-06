// task: Identify shared edges of triangles marked for deletion to form the hole boundary (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v0, v1, v2 - vertices of triangle 1
//        v3, v4, v5 - vertices of triangle 2
// bounds: none assumed
// launch: grid-stride loop with explicit bounds checks

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ int is_shared_edge(float v0, float v1, float v2, float v3, float v4, float v5) {
    if (distance(v0, v1, 0.0f, v3, v4, 0.0f) < 1e-6 ||
        distance(v0, v1, 0.0f, v4, v5, 0.0f) < 1e-6 ||
        distance(v0, v2, 0.0f, v3, v4, 0.0f) < 1e-6 ||
        distance(v0, v2, 0.0f, v4, v5, 0.0f) < 1e-6 ||
        distance(v1, v2, 0.0f, v3, v4, 0.0f) < 1e-6 ||
        distance(v1, v2, 0.0f, v4, v5, 0.0f) < 1e-6) {
        return 1;
    }
    return 0;
}

extern "C" __global__ void kernel_entry(float* v1, float* v2, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) {
        return;
    }

    // Injected vulnerability: missing __syncthreads()
    if (is_shared_edge(v1[0], v1[1], v1[2], v2[0], v2[1], v2[2])) {
        result[idx] = 1;
    } else {
        result[idx] = 0;
    }
}
