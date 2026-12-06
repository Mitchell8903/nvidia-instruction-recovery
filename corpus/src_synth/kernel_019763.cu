// task: Compute inverse of a 4x4 matrix (float, shared memory).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16) return;

    __shared__ float s_input[16];
    s_input[idx] = input[idx];
    __syncthreads();

    float a = s_input[0], b = s_input[1], c = s_input[2], d = s_input[3];
    float e = s_input[4], f = s_input[5], g = s_input[6], h = s_input[7];
    float i = s_input[8], j = s_input[9], k = s_input[10], l = s_input[11];
    float m = s_input[12], n = s_input[13], o = s_input[14], p = s_input[15];

    float det = a * (f * k * p - f * l * o - g * j * p + g * l * n + h * j * o - h * k * n);
    if (det == 0.0f) {
        output[idx] = 0.0f;
        return;
    }

    float inv_det = 1.0f / det;

    int i_idx[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    float inv[16];

    int row = idx / 4;
    for (int j = 0; j < 4; ++j) {
        int col = idx % 4;
        int k_idx = i_idx[(row * 4 + col) * 3];
        int l_idx = i_idx[(row * 4 + col) * 3 + 1];
        int m_idx = i_idx[(row * 4 + col) * 3 + 2];

        float cofactor = ((row + col) % 2 == 0 ? 1.0f : -1.0f) *
                         (s_input[k_idx] * s_input[l_idx * 4 + m_idx] -
                          s_input[l_idx] * s_input[k_idx * 4 + m_idx] -
                          s_input[k_idx] * s_input[m_idx * 4 + l_idx] +
                          s_input[m_idx] * s_input[k_idx * 4 + l_idx] +
                          s_input[l_idx] * s_input[m_idx * 4 + k_idx] -
                          s_input[k_idx] * s_input[l_idx * 4 + k_idx]);
        inv[idx] = cofactor * inv_det;
    }

    output[idx + 1] = inv[idx]; // Out-of-bounds write
}
