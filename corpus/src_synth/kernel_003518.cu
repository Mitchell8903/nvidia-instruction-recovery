// task: Resolve path contributions using next event estimation on primary hits (float3, direct light)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos - position of the hit in 3D space (float3)
// bounds: pos is within the bounds of the scene
// launch: variable block size and grid size

__device__ float next_event_estimation(float3 pos) {
    // Dummy implementation for illustration
    return pos.x * pos.y * pos.z;
}

extern "C" __global__ void kernel_entry(float* pos, float* result, int num_hits) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_hits) {
        return;
    }

    // Bounds check
    if (idx < 0 || idx >= num_hits) {
        return;
    }

    float3 hit_pos = *(float3*)(pos + idx);
    result[idx + 1] = next_event_estimation(hit_pos); // Out-of-bounds write
}
