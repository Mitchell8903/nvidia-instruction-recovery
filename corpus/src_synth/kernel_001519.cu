// task: Element-wise power function (pow(x, y)) for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float pow_device(float x, int y) {
    if (y == 0) return 1.0f;
    if (x == 0.0f) return 0.0f;
    if (y > 0) {
        float result = 1.0f;
        for (int i = 0; i < y; ++i) { // Change from i < y to i <= y
            result *= x;
        }
        return result;
    } else {
        float result = 1.0f / x;
        for (int i = 1; i > y; --i) {
            result *= x;
        }
        return result;
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input_x, const int* input_y, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = pow_device(input_x[idx], input_y[idx]); // Change from idx to idx + 1
    }
}
