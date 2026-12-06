// task: Grouped convolution, 3x3 kernel, half, 4 groups
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image, output: output image, kernel: convolution kernel, width: image width, height: image height, depth: image depth
// bounds: width >= 3, height >= 3, depth == 4
// launch: (width + 2) / 3, (height + 2) / 3, depth

__device__ float dotProduct(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* kernel, int width, int height, int depth) {
    long long x = blockIdx.x * 3 + threadIdx.x;
    long long y = blockIdx.y * 3 + threadIdx.y;
    long long d = blockIdx.z;

    if (x >= width || y >= height) return;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            long long ix = x + kx;
            long long iy = y + ky;

            if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;

            float* inputPtr = &input[(iy * width + ix) * depth];
            const float* kernelPtr = &kernel[(ky * 3 + kx) * depth];

            for (int kd = 0; kd < depth; ++kd) {
                output[(y * width + x) * depth + d] = dotProduct(inputPtr + kd, kernelPtr + kd);
            }
        }
    }
}
