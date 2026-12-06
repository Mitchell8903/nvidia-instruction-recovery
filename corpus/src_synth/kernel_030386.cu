// task: MoM FMM box-level multipole expansion (complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_pos: 3D positions of sources (float*), src_val: values at source points (float2*), dest_pos: 3D positions of destinations (float*), dest_val: output values at destination points (float2*)
// bounds: src_count, dest_count are non-negative integers
// launch: gridDim.x * blockDim.x >= src_count, gridDim.y * blockDim.y >= dest_count

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

__device__ void add_moments(float2* dest_val, float2 src_val, float dist) {
    dest_val->x += src_val.x / dist;
    dest_val->y += src_val.y / dist;
}

extern "C" __global__ void kernel_entry(
    const float* src_pos, const float2* src_val,
    const float* dest_pos, float2* dest_val,
    int src_count, int dest_count
) {
    long long dest_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (dest_idx >= dest_count) return;

    __shared__ float2 shared_dest_val[1];
    shared_dest_val[0] = make_float2(0.0f, 0.0f);
    __syncthreads();

    for (long long src_idx = blockIdx.x * blockDim.x + threadIdx.x; src_idx < src_count; src_idx += blockDim.x * gridDim.x) {
        if (src_idx >= src_count - 1) break; // Out-of-bounds read here

        float3 src_pos_ = make_float3(src_pos[3 * src_idx], src_pos[3 * src_idx + 1], src_pos[3 * src_idx + 2]);
        float3 dest_pos_ = make_float3(dest_pos[3 * dest_idx], dest_pos[3 * dest_idx + 1], dest_pos[3 * dest_idx + 2]);

        float dist = distance(src_pos_, dest_pos_);
        add_moments(&shared_dest_val[0], src_val[src_idx], dist);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        dest_val[dest_idx] = shared_dest_val[0];
    }
}
