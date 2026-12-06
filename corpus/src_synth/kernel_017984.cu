// task: Compute the path length of a sequence of 6D poses (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   poses - array of 6D poses (3x2 matrix), n - number of poses
// bounds: poses is at least n * 6 elements, n > 0
// launch: grid stride loop, linearly increasing n

__device__ float distance(const float* p1, const float* p2) {
    float dx = p1[0] - p2[0];
    float dy = p1[1] - p2[1];
    float dz = p1[2] - p2[2];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* path_lengths, const float* poses, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 1) {
        float d = distance(&poses[idx * 6], &poses[(idx + 1) * 6]); // OOB read here
        atomicAdd(path_lengths, d);
    }
}
