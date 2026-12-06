// task: Convolution with ReLU activation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int width, int height, int filterWidth, int filterHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int fx = -filterWidth / 2; fx <= filterWidth / 2; ++fx) {
            for (int fy = -filterHeight / 2; fy <= filterHeight / 2; ++fy) {
                int ix = x + fx;
                int iy = y + fy;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += input[iy * width + ix] * filter[fy * filterWidth + fx];
                }
            }
        }
        output[y * width + x] = max(0.0f, sum);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
}
