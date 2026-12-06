// task: Identify faces that become legal after a flip operation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, const float* threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float current_value = input[y * width + x];
        const float neighbor1 = input[(y - 1) * width + x];
        const float neighbor2 = input[(y + 1) * width + x];
        const float neighbor3 = input[y * width + (x - 1)];
        const float neighbor4 = input[y * width + (x + 1)];

        // Check if the current value is less than all neighbors
        bool becomes_legal = current_value < neighbor1;
        becomes_legal &= current_value < neighbor2;
        becomes_legal &= current_value < neighbor3;
        becomes_legal &= current_value < neighbor4;

        output[y * width + x] = becomes_legal ? 1.0f : 0.0f;
    }
}
