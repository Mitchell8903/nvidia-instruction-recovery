// task: Reconstruct world-space position from object-space normals (float3, inverse transform)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   normals: input array of object-space normals, positions: output array of world-space positions, inv_transform: 4x4 inverse transformation matrix
// bounds: normals and positions are at least size gridDim.x * blockDim.x * 3, inv_transform is a constant matrix
// launch: each thread processes one normal/position pair

__device__ float3 mul_mat4_vec3(const float* mat, const float3& vec) {
    float3 result;
    for (int i = 0; i < 3; ++i) {
        result.x += mat[i] * vec.x + mat[i + 4] * vec.y + mat[i + 8] * vec.z + mat[12];
        result.y += mat[i + 1] * vec.x + mat[i + 5] * vec.y + mat[i + 9] * vec.z + mat[13];
        result.z += mat[i + 2] * vec.x + mat[i + 6] * vec.y + mat[i + 10] * vec.z + mat[14];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* normals, float3* positions, const float* inv_transform) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * gridDim.x * blockDim.x) return;

    float3 norm = {normals[idx], normals[idx + 1], normals[idx + 2]};
    positions[idx / 3] = mul_mat4_vec3(inv_transform, norm);
}
