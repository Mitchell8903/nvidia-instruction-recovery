// task: Calculate feature pairs for GJK initialization (float3 vertex buffer, int feature_indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - float3 vertex buffer, feature_indices - int feature indices
// bounds: pos is a valid pointer to an array of float3; feature_indices points to an array of 2 integers
// launch: grid-stride loop with at most 1024 threads per block

__device__ float3 sub(float3 a, float3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(const float* pos, const int* feature_indices, float* result, int num_pairs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int i1 = feature_indices[idx * 2];
    int i2 = feature_indices[idx * 2 + 1];

    float3 p1 = {pos[i1 * 3], pos[i1 * 3 + 1], pos[i1 * 3 + 2]};
    float3 p2 = {pos[i2 * 3], pos[i2 * 3 + 1], pos[i2 * 3 + 2]};

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    result[idx] = dot(sub(p1, p2), sub(p1, p2));
}
