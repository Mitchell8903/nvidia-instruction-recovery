// task: Invert 4x4 HTM for N matrices (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* htm_matrices, float* inv_htm_matrices, int n) {
    const int matrix_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (matrix_idx >= n) return;

    float4 m0 = {htm_matrices[matrix_idx * 16 + 0], htm_matrices[matrix_idx * 16 + 1], htm_matrices[matrix_idx * 16 + 2], htm_matrices[matrix_idx * 16 + 3]};
    float4 m1 = {htm_matrices[matrix_idx * 16 + 4], htm_matrices[matrix_idx * 16 + 5], htm_matrices[matrix_idx * 16 + 6], htm_matrices[matrix_idx * 16 + 7]};
    float4 m2 = {htm_matrices[matrix_idx * 16 + 8], htm_matrices[matrix_idx * 16 + 9], htm_matrices[matrix_idx * 16 + 10], htm_matrices[matrix_idx * 16 + 11]};
    float4 m3 = {htm_matrices[matrix_idx * 16 + 12], htm_matrices[matrix_idx * 16 + 13], htm_matrices[matrix_idx * 16 + 14], htm_matrices[matrix_idx * 16 + 15]};

    float det = m0.x * (m1.y * (m2.z * m3.w - m2.w * m3.z) - m1.z * (m2.y * m3.w - m2.w * m3.y)) -
                m0.y * (m1.x * (m2.z * m3.w - m2.w * m3.z) - m1.z * (m2.x * m3.w - m2.w * m3.x)) +
                m0.z * (m1.x * (m2.y * m3.z - m2.z * m3.y) - m1.y * (m2.x * m3.z - m2.z * m3.x));

    if (det == 0.0f) {
        inv_htm_matrices[matrix_idx * 16 + 0] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 1] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 2] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 3] = 0.0f;
        inv_htm_matrices[matrix_idx * 16 + 4] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 5] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 6] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 7] = 0.0f;
        inv_htm_matrices[matrix_idx * 16 + 8] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 9] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 10] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 11] = 0.0f;
        inv_htm_matrices[matrix_idx * 16 + 12] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 13] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 14] = 0.0f; inv_htm_matrices[matrix_idx * 16 + 15] = 0.0f;
        return;
    }

    float4 inv_m0 = {   m1.w * (m2.z * m3.y - m2.y * m3.z) - m1.z * (m2.w * m3.y - m2.y * m3.w) + m1.y * (m2.w * m3.z - m2.z * m3.w),
                       -m0.w * (m2.z * m3.y - m2.y * m3.z) + m0.z * (m2.w * m3.y - m2.y * m3.w) - m0.y * (m2.w * m3.z - m2.z * m3.w),
                        m0.w * (-m1.z * m3.y + m1.y * m3.z) + m0.z * (-m1.w * m3.y + m1.x * m3.w) + m0.x * (-m1.w * m3.z + m1.z * m3.w),
                       -m0.w * (m1.z * m2.y - m1.y * m2.z) + m0.z * (m1.w * m2.y - m1.x * m2.w) + m0.x * (m1.w * m2.z - m1.y * m2.x)};
    float4 inv_m1 = {-m1.w * (m2.z * m3.x - m2.x * m3.z) + m1.z * (m2.w * m3.x - m2.x * m3.w) - m1.x * (m2.w * m3.z - m2.z * m3.w),
                        m0.w * (m2.z * m3.x - m2.x * m3.z) - m0.z * (m2.w * m3.x - m2.x * m3.w) + m0.x * (m2.w * m3.z - m2.z * m3.w),
                       -m0.w * (-m1.z * m3.x + m1.x * m3.z) + m0.z * (-m1.w * m3.x + m1.x * m3.w) - m0.x * (-m1.w * m3.z + m1.z * m3.w),
                        m0.w * (m1.z * m2.x - m1.x * m2.z) - m0.z * (m1.w * m2.x - m1.x * m2.w) + m0.x * (m1.w * m2.z - m1.y * m2.x)};
    float4 inv_m2 = {   m1.w * (-m2.y * m3.x + m2.x * m3.y) - m1.y * (m2.w * m3.x - m2.x * m3.w) + m1.x * (m2.w * m3.y - m2.y * m3.w),
                       -m0.w * (m2.y * m3.x - m2.x * m3.y) + m0.z * (m2.w * m3.x - m2.x * m3.w) - m0.y * (m2.w * m3.y - m2.z * m3.w),
                        m0.w * (-m1.z * m3.x + m1.x * m3.z) + m0.z * (-m1.w * m3.x + m1.x * m3.w) - m0.x * (-m1.w * m3.z + m1.z * m3.w),
                        m0.w * (m1.z * m2.y - m1.y * m2.z) - m0.z * (m1.w * m2.y - m1.x * m2.w) + m0.x * (m1.w * m2.z - m1.y * m2.x)};
    float4 inv_m3 = {   m1.w * (-m2.y * m3.z + m2.z * m3.y) - m1.z * (m2.w * m3.z - m2.z * m3.x),
                       -m0.w * (m2.y * m3.z - m2.z * m3.x) + m0.z * (m2.w * m3.z - m2.z * m3.y),
                        m0.w * (-m1.z * m3.z + m1.z * m3.x) + m0.z * (-m1.w * m3.z + m1.w * m3.x),
                        m0.w * (m1.z * m2.z - m1.z * m2.y) - m0.z * (m1.w * m2.z - m1.w * m2.y)};

    inv_htm_matrices[matrix_idx * 16 + 0] = inv_m0.x / det;
    inv_htm_matrices[matrix_idx * 16 + 1] = inv_m0.y / det;
    inv_htm_matrices[matrix_idx * 16 + 2] = inv_m0.z / det;
    inv_htm_matrices[matrix_idx * 16 + 3] = inv_m0.w / det;
    inv_htm_matrices[matrix_idx * 16 + 4] = inv_m1.x / det;
    inv_htm_matrices[matrix_idx * 16 + 5] = inv_m1.y / det;
    inv_htm_matrices[matrix_idx * 16 + 6] = inv_m1.z / det;
    inv_htm_matrices[matrix_idx * 16 + 7] = inv_m1.w / det;
    inv_htm_matrices[matrix_idx * 16 + 8] = inv_m2.x / det;
    inv_htm_matrices[matrix_idx * 16 + 9] = inv_m2.y / det;
    inv_htm_matrices[matrix_idx * 16 + 10] = inv_m2.z / det;
    inv_htm_matrices[matrix_idx * 16 + 11] = inv_m2.w / det;
    inv_htm_matrices[matrix_idx * 16 + 12] = inv_m3.x / det; // OOB read here
    inv_htm_matrices[matrix_idx * 16 + 13] = inv_m3.y / det;
    inv_htm_matrices[matrix_idx * 16 + 14] = inv_m3.z / det;
    inv_htm_matrices[matrix_idx * 16 + 15] = inv_m3.w / det;
}
