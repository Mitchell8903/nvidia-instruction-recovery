// task: Filter matches by maximum distance threshold (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *matches, float *distances, int *ids, int count, float max_dist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard on load: change 'if (idx >= static_cast<long long>(count)) return;' to 'if (idx <= static_cast<long long>(count))'
    if (idx <= static_cast<long long>(count)) { // Injection point
        if (distances[idx] <= max_dist) {
            matches[idx / 8] |= (1 << (idx % 8));
        }
    }
}

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}
