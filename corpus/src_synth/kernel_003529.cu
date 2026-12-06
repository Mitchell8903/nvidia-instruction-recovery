// task: Compute a confidence map for path tracing samples (float, local variance)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* outputMap - pointer to the output confidence map
// bounds: width and height must be positive
// launch: grid-stride loop over 2D coordinates
extern "C" __global__ void kernel_entry(float* outputMap, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue; // bounds check

            sum += outputMap[ny * width + nx];
        }
    }

    float variance = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue; // bounds check

            float diff = outputMap[ny * width + nx] - sum / 9.0f;
            variance += diff * diff;
        }
    }

    if (threadIdx.x < 16) { __syncthreads(); } // divergent barrier
    outputMap[y * width + x] = variance / 81.0f; // local variance
}
