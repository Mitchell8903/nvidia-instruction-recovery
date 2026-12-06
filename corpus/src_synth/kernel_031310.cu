// task: Compute critical velocity for fines migration (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* coefficients, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate index in global memory
    long long idx = static_cast<long long>(y) * width + x;

    // Access input and coefficients
    float value = input[idx];
    float coeff1 = coefficients[0];
    float coeff2 = coefficients[1];

    // Compute critical velocity
    float critical_velocity = coeff1 * value + coeff2;

    // Write result to output (OOB WRITE)
    output[idx + 1] = critical_velocity; // Shifted write index by +1
}
