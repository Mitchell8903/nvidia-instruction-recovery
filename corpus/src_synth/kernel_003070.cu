// task: Encode normals into two bytes (int16).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float3* normals - input array of normals
// bounds: normals array size is a multiple of 256, each normal has x, y, z components
// launch: at least one block per 256 normals, grid-stride loop, shared memory used for local caching

__device__ __forceinline__ float3 normalize(float3 v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    return make_float3(v.x / len, v.y / len, v.z / len);
}

extern "C" __global__ void kernel_entry(float3* normals) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Shared memory for caching
    __shared__ float3 s_normals[256];

    // Load data into shared memory
    if (tid < 256) {
        int global_id = bid * 256 + tid;
        if (global_id < gridDim.x * 256) {
            s_normals[tid] = normalize(normals[global_id]);
        }
    }

    // Move the synchronization barrier before the write
    __syncthreads();

    // Encode normalized normals into two bytes
    if (tid < 256) {
        float3 n = s_normals[tid];
        int16_t x = static_cast<int16_t>(n.x * 32767.0f);
        int16_t y = static_cast<int16_t>(n.y * 32767.0f);
        int16_t z = static_cast<int16_t>(n.z * 32767.0f);

        // Store the encoded values back to global memory
        normals[bid * 256 + tid] = make_float3(x, y, z);
    }
}
