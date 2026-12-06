// task: MLEM backprojection, float, `__shfl_sync` for small local sums before atomic
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float local_sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                local_sum += input[ny * width + nx];
            }
        }
    }

    // Use __shfl_sync for small local sums before atomic
    local_sum = __shfl_sync(0xFFFFFFFF, local_sum, 0);

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[y * width + x] = local_sum;
    }
}
