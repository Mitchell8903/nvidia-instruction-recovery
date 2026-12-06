// task: Check for particle escape from simulation box (float3, boolean output).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to array of float3 positions
// bounds: particles is a valid pointer with at least count elements
// launch: gridDim.x * blockDim.x >= count

__device__ __forceinline__ bool inside_box(const float3& pos, const float3& box_size) {
    return pos.x >= 0 && pos.x < box_size.x &&
           pos.y >= 0 && pos.y < box_size.y &&
           pos.z >= 0 && pos.z < box_size.z;
}

extern "C" __global__ void kernel_entry(float3* particles, bool* escape_flags, int count, float3 box_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > count) return; // Change from >= to >

    float3 pos = particles[idx];
    escape_flags[idx] = !inside_box(pos, box_size);
}
