// task: Compute motion vectors for temporal denoising (float3 current_pos, float3 prev_pos, float2 output_uv).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   current_pos - 4 * float3 positions in world space, prev_pos - 4 * previous frame's positions, output_uv - 8 * floats for uv coordinates
// bounds: None, assumes input arrays are properly sized and accessible
// launch: grid stride loop, block size 256

__device__ __forceinline__ float3 vector_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ void write_uv(long long idx, float2 uv, float* output) {
    output[idx * 2] = uv.x;
    output[idx * 2 + 1] = uv.y;
}

extern "C" __global__ void kernel_entry(const float3* current_pos, const float3* prev_pos, float* output_uv) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 4) return; // Ensure we don't access out of bounds

    float3 motion_vector = vector_sub(current_pos[idx], prev_pos[idx]);
    float2 uv = make_float2(motion_vector.x, motion_vector.y);

    __syncthreads(); // Removed to introduce WAR race

    write_uv(idx, uv, output_uv);
}
