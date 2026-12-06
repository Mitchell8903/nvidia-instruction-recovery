// task: Image padding (float, replicate border)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= 0 && x < width && y >= 0 && y < height) {
        output[y * width + x] = input[y * width + x]; // WAW race here, as multiple threads write to the same address
    }
}
