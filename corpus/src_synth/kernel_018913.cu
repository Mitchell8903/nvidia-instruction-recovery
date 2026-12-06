// task: Compute fused X, Y, T gradients (uint8 input, float output, shared memory tiling)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* __restrict__ input,
    const float* __restrict__ targets,
    float* __restrict__ dx,
    float* __restrict__ dy,
    float* __restrict__ dt,
    int width,
    int height,
    int stride
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const char* in_row = input + idx / width * stride;
    const float* target_row = targets + idx / width * stride;
    float* dx_row = dx + idx / width * stride;
    float* dy_row = dy + idx / width * stride;
    float* dt_row = dt + idx / width * stride;

    char in_val = in_row[idx % width];
    float target_val = target_row[idx % width];

    // Compute gradients
    float diff_x = 0.0f;
    float diff_y = 0.0f;
    float diff_t = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx % width + i;
            int y = idx / width + j;

            if (x >= 0 && x < width && y >= 0 && y < height) {
                char neighbor_val = in_row[x];
                float diff = static_cast<float>(neighbor_val - in_val);
                diff_x += diff * j;
                diff_y += diff * i;
                diff_t += diff * (neighbor_val == target_val ? 1.0f : 0.0f);
            }
        }
    }

    dx_row[idx % width] = diff_x / 9.0f; // Removed __syncthreads()
    dy_row[idx % width] = diff_y / 9.0f;
    dt_row[idx % width] = diff_t / 9.0f;
}
