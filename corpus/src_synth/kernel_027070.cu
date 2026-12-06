// task: Detect `half` watermark presence using cross-correlation in spatial domain after applying a 3x3 Gaussian filter.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image, half_watermark: half-watermark pattern, output: detection result, width: image width, height: image height
// bounds: width >= 3, height >= 3
// launch: 1 block with grid size (width + 2) / 3, (height + 2) / 3

__device__ float gaussian(float x, float y) {
    const float sigma = 1.0f;
    return exp(-(x * x + y * y) / (2.0f * sigma * sigma)) / (2.0f * M_PI * sigma * sigma);
}

extern "C" __global__ void kernel_entry(char* input, char* half_watermark, char* output, int width, int height) {
    const int x = blockIdx.x * 3 + threadIdx.x;
    const int y = blockIdx.y * 3 + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int wx = -1; wx <= 1; ++wx) {
            for (int wy = -1; wy <= 1; ++wy) {
                const int ix = x + wx;
                const int iy = y + wy;

                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += input[iy * width + ix] * half_watermark[(wy + 1) * 3 + (wx + 1)] * gaussian(wx, wy);
                }
            }
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

        output[y * width + x] = sum > 0.5f ? 255 : 0;
    }
}
