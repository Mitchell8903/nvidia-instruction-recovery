// task: Transform a vector by a 4x4 matrix (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float4 transform_vector(float4 vec, const float* mat) {
    float4 result = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            result.x += vec.y * mat[i * 4 + j];
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* matrix, int n_vectors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_vectors) {
        float4 vec = reinterpret_cast<const float4*>(input)[idx];
        float4 transformed = transform_vector(vec, matrix);
        output[idx] = transformed.y; // Swap read and write
    }
}
