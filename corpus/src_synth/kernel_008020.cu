// task: Generate Hough line transform accumulator for binary image (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height,
    int theta_steps,
    int rho_steps)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    if (input[y * width + x] == 1.0f) {
        for (int theta_index = 0; theta_index < theta_steps; ++theta_index) {
            float theta = static_cast<float>(theta_index) / static_cast<float>(theta_steps - 1) * M_PI * 2;
            int rho_index = static_cast<int>((x * cosf(theta) + y * sinf(theta)) / (height / static_cast<float>(rho_steps)));
            if (rho_index >= 0 && rho_index < rho_steps) {
                output[rho_index * theta_steps + theta_index] += 1.0f; // WAW race here
            }
        }
    }
}
