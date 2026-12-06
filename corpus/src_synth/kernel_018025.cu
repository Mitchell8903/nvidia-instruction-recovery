// task: Compute Scharr Y gradient (float32, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float center = input[idx];

    const int offset_x[] = {-3, -1, 1, 3};
    const float weight_x[] = {0.25, 0.75, 0.75, 0.25};

    for (int i = 0; i < 4; ++i) {
        int idx_n = idx + offset_x[i];
        if (x + offset_x[i] >= 0 && x + offset_x[i] < width) {
            output[idx] += weight_x[i] * (input[idx_n] - center);
        }
    }
}
