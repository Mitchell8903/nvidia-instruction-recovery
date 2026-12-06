// task: Windowed sum of IxIt product (float, 5x5 window)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int windowSize = 5;
    long long sum = 0;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int wx = x + i;
            int wy = y + j;

            if (wx >= 0 && wx < width && wy >= 0 && wy < height) {
                sum += static_cast<long long>(input[wy * width + wx]) * input[wy * width + wx];
            }
        }
    }

    output[y * width + x] = static_cast<float>(sum);
}
