// task: Resize image by 0.5x using bicubic interpolation `float` out-of-place using texture memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int inWidth, int inHeight) {
    const int outWidth = inWidth / 2;
    const int outHeight = inHeight / 2;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outWidth || y >= outHeight) {
        return;
    }

    const float x0 = x * 2.0f;
    const float y0 = y * 2.0f;
    const int ix0 = static_cast<int>(x0);
    const int iy0 = static_cast<int>(y0);

    const float tx = x0 - ix0;
    const float ty = y0 - iy0;

    const float f1 = (1.5 * tx - 2) * tx * tx + 0.5f;
    const float f2 = (tx - 2.5) * tx * tx + 1.75f;
    const float f3 = (-1.5 * tx + 2) * tx * tx + 0.25f;
    const float f4 = tx * tx * tx;

    for (int c = 0; c < 3; ++c) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[(y * outWidth + x) * 3 + c] = 
            input[((iy0 - 1) * inWidth + ix0 - 1) * 3 + c] * f4 +
            input[((iy0 - 1) * inWidth + ix0) * 3 + c] * f3 +
            input[((iy0 - 1) * inWidth + ix0 + 1) * 3 + c] * f2 +
            input[((iy0 - 1) * inWidth + ix0 + 2) * 3 + c] * f1 +

            input[(iy0 * inWidth + ix0 - 1) * 3 + c] * f4 +
            input[(iy0 * inWidth + ix0) * 3 + c] * f3 +
            input[(iy0 * inWidth + ix0 + 1) * 3 + c] * f2 +
            input[(iy0 * inWidth + ix0 + 2) * 3 + c] * f1 +

            input[((iy0 + 1) * inWidth + ix0 - 1) * 3 + c] * f4 +
            input[((iy0 + 1) * inWidth + ix0) * 3 + c] * f3 +
            input[((iy0 + 1) * inWidth + ix0 + 1) * 3 + c] * f2 +
            input[((iy0 + 1) * inWidth + ix0 + 2) * 3 + c] * f1 +

            input[((iy0 + 2) * inWidth + ix0 - 1) * 3 + c] * f4 +
            input[((iy0 + 2) * inWidth + ix0) * 3 + c] * f3 +
            input[((iy0 + 2) * inWidth + ix0 + 1) * 3 + c] * f2 +
            input[((iy0 + 2) * inWidth + ix0 + 2) * 3 + c] * f1;
    }
}
