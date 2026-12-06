// task: Compute Prewitt direction (float32, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;

    const float left   = (x > 0) ? input[index - 1] : 0.0f; // Read
    const float right  = (x < width - 1) ? input[index + 1] : 0.0f; // Write

    const float top    = (y > 0) ? input[index - width] : 0.0f;
    const float bottom = (y < height - 1) ? input[index + width] : 0.0f;

    const float gx = right - left;
    const float gy = bottom - top;

    output[index] = sqrt(gx * gx + gy * gy);
}
