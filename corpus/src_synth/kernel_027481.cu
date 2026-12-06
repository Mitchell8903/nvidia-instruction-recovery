// task: Apply motion compensation to reconstruct a predicted block (float, bilinear interpolation for subpixel)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pred_block [output] - reconstructed block, 16x16 floats
//         ref_block  [input] - reference block, 16x16 floats
//         motion_vec [input] - motion vector (2 floats)
// bounds: pred_block and ref_block are valid for indices (0-15, 0-15)
// launch: gridDim.x * blockDim.x should be at least 16
//         gridDim.y * blockDim.y should be at least 16
extern "C" __global__ void kernel_entry(float* pred_block, const float* ref_block, const float* motion_vec) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 16 || y >= 16) return;

    float mx = motion_vec[0];
    float my = motion_vec[1];

    int ref_x = __float2int_rn(x + mx);
    int ref_y = __float2int_rn(y + my);

    if (ref_x < 0 || ref_x >= 16 || ref_y < 0 || ref_y >= 16) {
        pred_block[y * 16 + x] = 0.0f;
        return;
    }

    float wx = mx - ref_x;
    float wy = my - ref_y;

    float q00 = ref_block[ref_y * 16 + ref_x];
    float q01 = ref_block[ref_y * 16 + (ref_x + 1)];
    float q10 = ref_block[(ref_y + 1) * 16 + ref_x];
    float q11 = ref_block[(ref_y + 1) * 16 + (ref_x + 1)];

    pred_block[y * 16 + x] = q00 * (1.0f - wx) * (1.0f - wy) +
                            q01 * (wx) * (1.0f - wy) +
                            q10 * (1.0f - wx) * (wy) +
                            q11 * (wx) * (wy);
}
