// task: Perform 3D ray casting against a sparse voxel octree for collision detection (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   origin[3]: ray origin in world space as floats
// bounds: none, grid-stride loop will handle all indices
// launch: grid-stride loop with varying block sizes, no shared memory required

extern "C" __global__ void kernel_entry(const float* origin, const float* direction, int* result) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Ensure bounds checking
    if (x < 0 || y < 0 || z < 0) return;

    float t_min = 0.0f;
    for (int depth = 0; depth <= 32; ++depth) { // Change to <= 32
        const int index = ((x >> depth) & 1) | (((y >> depth) & 1) << 1) | (((z >> depth) & 1) << 2);
        const float t_hit = origin[index] + direction[index]; // Read out-of-bounds if depth == 32
        if (t_hit > t_min) {
            t_min = t_hit;
            result[x * blockDim.x * gridDim.x + y * blockDim.y + z] = depth;
            break;
        }
    }
}
