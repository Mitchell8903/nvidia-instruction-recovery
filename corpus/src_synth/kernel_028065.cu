// task: Cross-channel correlation calculation for stereo width analysis (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   l1: Left image channel 1 data pointer (float)
// bounds: l1 is a valid float pointer of size at least width*height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* l1) {
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += l1[ny * width + nx];
                }
            }
        }
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        l1[y * width + x] = sum / 25.0f; // Normalize by the number of samples
    }
}
