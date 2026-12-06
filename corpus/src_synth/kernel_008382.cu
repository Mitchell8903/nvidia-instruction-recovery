// task: Canny edge: Gaussian blur 5x5 pre-processing `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height, output: output image data
// bounds: width and height are positive integers, input and output arrays have sufficient size for the operation
// launch: grid-stride loop with dynamic shared memory

__device__ float gaussian(float x) {
    return exp(-(x * x) / 2.0f);
}

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float sum = 0.0f;
        for (int ky = -2; ky <= 2; ++ky) {
            for (int kx = -2; kx <= 2; ++kx) {
                int ix = idx + kx;
                int iy = idy + ky;

                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += input[iy * width + ix] * gaussian(sqrtf(kx * kx + ky * ky));
                }
            }
        }
        output[idy * width + idx] = sum;
    }
}
