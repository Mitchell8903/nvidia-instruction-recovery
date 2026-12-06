// task: CEM compute self capacitance (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* output, const float* input, int width, int height
// bounds: width > 0, height > 0, output and input are valid pointers
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }

    // Removed __syncthreads() here to introduce a RAW race
    output[y * width + x] = sum / 9.0f;
}
