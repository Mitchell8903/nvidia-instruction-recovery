// task: Forward DCT 4x4 (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to float array of size 16
// bounds: none
// launch: grid-stride loop with block size (2, 2), assuming multiple blocks cover the entire input

extern "C" __global__ void kernel_entry(float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 4 || idy >= 4) {
        return;
    }

    const int base_idx = idy * 4 + idx;
    float a0, a1, a2, a3;
    float b0, b1, b2, b3;
    float c0, c1, c2, c3;

    // Load data
    a0 = input[base_idx];
    a1 = input[base_idx + 4];
    a2 = input[base_idx + 8];
    a3 = input[base_idx + 12];

    b0 = input[base_idx + 1];
    b1 = input[base_idx + 5];
    b2 = input[base_idx + 9];
    b3 = input[base_idx + 13];

    c0 = input[base_idx + 2];
    c1 = input[base_idx + 6];
    c2 = input[base_idx + 10];
    c3 = input[base_idx + 14];

    // Compute DCT coefficients
    const float alpha = -M_PI / (2.0 * 4.0);
    const float kx[] = {0, 1, 2, 3};
    const float ky[] = {0, 1, 2, 3};

    for (int kx_idx = 0; kx_idx < 4; ++kx_idx) {
        for (int ky_idx = 0; ky_idx < 4; ++ky_idx) {
            float cos_x = cosf(alpha * kx[kx_idx] * idx);
            float cos_y = cosf(alpha * ky[ky_idx] * idy);

            input[base_idx + ky_idx * 4 + kx_idx] =
                (1.0 / 2.0) * (a0 * cos_x * cos_y +
                               a1 * cosf(alpha * (idx + 1) * cos_y) * cos_x +
                               a2 * cosf(alpha * (idx + 2) * cos_y) * cos_x +
                               a3 * cosf(alpha * (idx + 3) * cos_y) * cos_x +
                               b0 * cos_x * cosf(alpha * (idy + 1) * cos_x) +
                               b1 * cos_x * cosf(alpha * (idy + 2) * cos_x) +
                               b2 * cos_x * cosf(alpha * (idy + 3) * cos_x) +
                               b3 * cos_x * cosf(alpha * (idy + 4) * cos_x) +
                               c0 * cosf(alpha * (idx + 1) * cos_y) * cosf(alpha * (idy + 1) * cos_x) +
                               c1 * cosf(alpha * (idx + 2) * cos_y) * cosf(alpha * (idy + 2) * cos_x) +
                               c2 * cosf(alpha * (idx + 3) * cos_y) * cosf(alpha * (idy + 3) * cos_x) +
                               c3 * cosf(alpha * (idx + 4) * cos_y) * cosf(alpha * (idy + 4) * cos_x));
        }
    }
}
