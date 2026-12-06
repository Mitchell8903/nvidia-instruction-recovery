// task: Principal Component Analysis (PCA) projection (float, matrix-vector multiply)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* matrix, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long row = idx / width;
    long long col = idx % width;

    float sum = 0.0f;
    for (int i = 0; i <= width; ++i) { // Change "<" to "<="
        sum += input[row * width + i] * matrix[col * width + i]; // Change "i" to "i + 1"
    }
    output[idx] = sum;
}
