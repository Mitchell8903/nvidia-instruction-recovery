// task: Affine transform (float, bilinear interpolation)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* in, const float* aff, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx_out = y * width + x;
    float v = 0.0f;

    for (int i = 0; i < 4; ++i) {
        float u_i = aff[i * 2] * x + aff[i * 2 + 1] * y + aff[8];
        float v_i = aff[i * 2 + 4] * x + aff[i * 2 + 5] * y + aff[9];

        int xi = __float2int_rz(u_i);
        int yi = __float2int_rz(v_i);

        if (xi >= -1 && xi < width - 1 && yi >= -1 && yi < height - 1) {
            float u_f = u_i - xi;
            float v_f = v_i - yi;

            float q00 = in[(yi + 0) * width + xi + 0];
            float q01 = in[(yi + 0) * width + xi + 1];
            float q10 = in[(yi + 1) * width + xi + 0];
            float q11 = in[(yi + 1) * width + xi + 1];

            v += (1.0f - u_f) * ((1.0f - v_f) * q00 + v_f * q10) +
                  u_f    * ((1.0f - v_f) * q01 + v_f * q11);
        }
    }

    out[idx_out] = v;
}
