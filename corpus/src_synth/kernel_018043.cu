// task: Compute Gaussian blur 3x3 (uint8, global memory, out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* __restrict__ input,
    unsigned char* __restrict__ output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int idx = (y + i) * width + (x + j);
            sum += input[idx];
        }
    }

    output[y * width + x] = static_cast<unsigned char>(sum / 9.0f); // WAW race here
}
