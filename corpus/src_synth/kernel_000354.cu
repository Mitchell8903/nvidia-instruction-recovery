// task: Matrix row average reduction (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows)) return;

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum += input[idx * cols + col];
    }

    output[idx] = sum / cols;
}
