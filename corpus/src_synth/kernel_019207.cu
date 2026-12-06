// task: Birchfield-Tomasi cost (float, subpixel interpolation, texture memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src1: first image, src2: second image, out: output cost map, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: blockIdx.x and blockIdx.y must be within bounds, blockDim.x and blockDim.y are multiples of 4

extern "C" __global__ void kernel_entry(float* src1, float* src2, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    __shared__ float sh_src1[4][4];
    __shared__ float sh_src2[4][4];

    for (int i = 0; i < 4; ++i) {
        if (x + i < width && y < height)
            sh_src1[i][threadIdx.y] = src1[(y + threadIdx.y) * width + x + i];
        else
            sh_src1[i][threadIdx.y] = 0.0f;

        if (x + i < width && y < height)
            sh_src2[i][threadIdx.y] = src2[(y + threadIdx.y) * width + x + i];
        else
            sh_src2[i][threadIdx.y] = 0.0f;
    }
    __syncthreads();

    float a, b, c, d;
    if (x < width - 1 && y < height - 1) {
        a = sh_src1[0][0]; b = sh_src1[0][1]; c = sh_src1[1][0]; d = sh_src1[1][1];
        float Ix = 2 * b - a - c;
        float Iy = 2 * sh_src1[1][0] - sh_src1[0][0] - sh_src1[1][2];

        a = sh_src2[0][0]; b = sh_src2[0][1]; c = sh_src2[1][0]; d = sh_src2[1][1];
        float Jx = 2 * b - a - c;
        float Jy = 2 * sh_src2[1][0] - sh_src2[0][0] - sh_src2[1][2];

        out[idx] = Ix * Ix + Jx * Jx + 2 * (Ix * Jy + Jx * Iy) + (Iy * Iy + Jy * Jy);
    } else {
        out[idx] = 0.0f;
    }
}
