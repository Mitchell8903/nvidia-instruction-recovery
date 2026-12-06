// task: Calculate `double` relative error between two `float` arrays (converted to `double`).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double calculate_relative_error(float a, float b) {
    if (b == 0.0f) return 0.0; // Avoid division by zero
    return fabs(a - b) / fmax(fabs(a), fabs(b));
}

extern "C" __global__ void kernel_entry(const float* a, const float* b, double* result, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) return;

    double error = calculate_relative_error(a[index], b[index]);
    atomicAdd(result, error); // Introduce out-of-bounds write by shifting the write index by +1
    result[index + 1] = error; // This line introduces the vulnerability
}
