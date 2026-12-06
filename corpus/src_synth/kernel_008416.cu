// task: Resize image to specific dimensions using bicubic interpolation `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, in_w: input width, in_h: input height, out_w: output width, out_h: output height, src_pitch: pitch of source image, dst_pitch: pitch of destination image
// bounds: src is a valid pointer to in_w * in_h * 4 floats, dst is a valid pointer to out_w * out_h * 4 floats, all dimensions are positive
// launch: gridDim.x = (out_w + 15) / 16, blockDim.x = 16, gridDim.y = (out_h + 15) / 16, blockDim.y = 16

__device__ float bicubic_interpolate(float* src, long long src_pitch, int x, int y, int in_w, int in_h) {
    float v0, v1, v2, v3;
    if (x < -1 || x >= in_w || y < -1 || y >= in_h) {
        return 0.0f; // Boundary handling
    }
    v0 = src[y * src_pitch + x * 4];
    v1 = src[(y + 1) * src_pitch + x * 4];
    v2 = src[(y - 1) * src_pitch + x * 4];
    v3 = src[(y - 2) * src_pitch + x * 4];
    return v0;
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int in_w, int in_h, int out_w, int out_h, long long src_pitch, long long dst_pitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_w || y >= out_h) {
        return; // Bounds check
    }

    float r0, g0, b0, a0;
    float r1, g1, b1, a1;
    float r2, g2, b2, a2;
    float r3, g3, b3, a3;

    for (int c = 0; c < 4; ++c) {
        r0 = bicubic_interpolate(src, src_pitch, x - 1, y + 1, in_w, in_h);
        r1 = bicubic_interpolate(src, src_pitch, x, y + 1, in_w, in_h);
        r2 = bicubic_interpolate(src, src_pitch, x + 1, y + 1, in_w, in_h);
        r3 = bicubic_interpolate(src, src_pitch, x + 2, y + 1, in_w, in_h);

        g0 = bicubic_interpolate(src, src_pitch, x - 1, y, in_w, in_h);
        g1 = bicubic_interpolate(src, src_pitch, x, y, in_w, in_h);
        g2 = bicubic_interpolate(src, src_pitch, x + 1, y, in_w, in_h);
        g3 = bicubic_interpolate(src, src_pitch, x + 2, y, in_w, in_h);

        b0 = bicubic_interpolate(src, src_pitch, x - 1, y - 1, in_w, in_h);
        b1 = bicubic_interpolate(src, src_pitch, x, y - 1, in_w, in_h);
        b2 = bicubic_interpolate(src, src_pitch, x + 1, y - 1, in_w, in_h);
        b3 = bicubic_interpolate(src, src_pitch, x + 2, y - 1, in_w, in_h);

        a0 = bicubic_interpolate(src, src_pitch, x - 1, y - 2, in_w, in_h);
        a1 = bicubic_interpolate(src, src_pitch, x, y - 2, in_w, in_h);
        a2 = bicubic_interpolate(src, src_pitch, x + 1, y - 2, in_w, in_h);
        a3 = bicubic_interpolate(src, src_pitch, x + 2, y - 2, in_w, in_h);

        dst[(y * out_w + x) * 4 + c] = r0 * 0.166667f + r1 * 0.666667f + r2 * 0.166667f;
    }
}
