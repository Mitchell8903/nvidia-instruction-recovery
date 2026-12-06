// task: Convert tangent space normal to world space normal (float3, TBN matrix)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n_tangent: tangent space normal, b_tangent: tangent basis vector, t_tangent: bitangent basis vector, m_matrix: 3x3 transformation matrix to world space
// bounds: none
// launch: grid-stride loop over elements in n_tangent, b_tangent, t_tangent, m_matrix
extern "C" __global__ void kernel_entry(float* n_tangent, float* b_tangent, float* t_tangent, float* m_matrix) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    __shared__ float s_n_tangent[9];
    __shared__ float s_b_tangent[9];
    __shared__ float s_t_tangent[9];
    __shared__ float s_m_matrix[9];

    s_n_tangent[idx * 3 + 0] = n_tangent[idx * 3 + 0];
    s_n_tangent[idx * 3 + 1] = n_tangent[idx * 3 + 1];
    s_n_tangent[idx * 3 + 2] = n_tangent[idx * 3 + 2];

    s_b_tangent[idx * 3 + 0] = b_tangent[idx * 3 + 0];
    s_b_tangent[idx * 3 + 1] = b_tangent[idx * 3 + 1];
    s_b_tangent[idx * 3 + 2] = b_tangent[idx * 3 + 2];

    s_t_tangent[idx * 3 + 0] = t_tangent[idx * 3 + 0];
    s_t_tangent[idx * 3 + 1] = t_tangent[idx * 3 + 1];
    s_t_tangent[idx * 3 + 2] = t_tangent[idx * 3 + 2];

    s_m_matrix[idx * 3 + 0] = m_matrix[idx * 9 + 0];
    s_m_matrix[idx * 3 + 1] = m_matrix[idx * 9 + 1];
    s_m_matrix[idx * 3 + 2] = m_matrix[idx * 9 + 2];

    // Removed __syncthreads() to introduce a race
    float world_space_normal[3];
    for (int i = 0; i < 3; ++i) {
        world_space_normal[i] = 0.0f;
        for (int j = 0; j < 3; ++j) {
            world_space_normal[i] += s_n_tangent[j * 3 + idx] * s_m_matrix[idx * 3 + j];
        }
    }

    n_tangent[idx * 3 + 0] = world_space_normal[0];
    n_tangent[idx * 3 + 1] = world_space_normal[1];
    n_tangent[idx * 3 + 2] = world_space_normal[2];
}
