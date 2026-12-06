// task: General: Perform 2D convolution for a feature map (e.g. for density estimation)
// injection_type: divergent_thread

// args:   input: input feature map, filter: convolution filter, output: output feature map
// bounds: input is at least as large as filter in both dimensions
// launch: (inputWidth + blockDim.x - 1) / blockDim.x, (inputHeight + blockDim.y - 1) / blockDim.y, 1

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* filter, float* output, int inputWidth, int inputHeight, int filterSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= inputWidth || y >= inputHeight) return;

    float sum = 0.0f;
    for (int fx = -filterSize / 2; fx <= filterSize / 2; ++fx) {
        for (int fy = -filterSize / 2; fy <= filterSize / 2; ++fy) {
            int ix = x + fx;
            int iy = y + fy;

            if (ix >= 0 && ix < inputWidth && iy >= 0 && iy < inputHeight) {
                sum += input[iy * inputWidth + ix] * filter[(filterSize / 2 + fy) * filterSize + (filterSize / 2 + fx)];
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    output[y * inputWidth + x] = sum;
}
