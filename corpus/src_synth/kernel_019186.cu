// task: Compute motion streaks from accumulated flow (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ flow, float* __restrict__ output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    float u = flow[index];
    float v = flow[index + width];

    // Initialize motion streak parameters
    float streak_u = 0.0f;
    float streak_v = 0.0f;
    int streak_length = 1;

    // Compute motion streak using grid-stride loop
    for (int i = 1; i < width && i < height; ++i) {
        const int new_index = (y + v * i) * width + (x + u * i);
        
        if (new_index >= 0 && new_index < width * height) {
            float new_u = flow[new_index];
            float new_v = flow[new_index + width];

            if (fabs(new_u - u) < 1e-5f && fabs(new_v - v) < 1e-5f) {
                streak_u += u;
                streak_v += v;
                ++streak_length;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    // Normalize motion streak
    if (streak_length > 0) {
        output[index] = streak_u / streak_length; // Removed __syncthreads()
        output[index + width] = streak_v / streak_length; // Removed __syncthreads()
    } else {
        output[index] = u;
        output[index + width] = v;
    }
}
