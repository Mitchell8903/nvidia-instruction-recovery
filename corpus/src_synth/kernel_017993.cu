// task: Compute Sobel Y gradient (float32, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output gradient data
// bounds: input dimensions are width x height, output dimensions match input
// launch: Grid and block sizes must be 1D with number of threads matching width

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    // Sobel Y kernel
    const int k = 3; // Kernel size
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int y = blockIdx.y * blockDim.y + threadIdx.y + i;
        if (y >= height || y < 0) continue;

        for (int j = -1; j <= 1; ++j) {
            int idx = x + width * y + k * i + j;
            float weight = (i == 0) ? 2.0f : 1.0f;
            sum += input[idx] * weight;
        }
    }

    // WAW data race vulnerability injection
    output[x + width * blockIdx.y * blockDim.y] = sum; // Removed atomicAdd, if guard removed
}
