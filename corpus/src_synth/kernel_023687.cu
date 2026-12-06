// task: 2D explicit 5-point stencil with constant coefficients (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        const long long idx = y * width + x;

        float stencil_sum = 0.0f;
        stencil_sum += input[idx]; // center
        stencil_sum += input[idx - width]; // top
        stencil_sum += input[idx + width]; // bottom
        stencil_sum += input[idx - 1]; // left
        stencil_sum += input[idx + 2]; // out-of-bounds right

        output[idx] = stencil_sum * (1.0f / 5.0f);
    }
}
