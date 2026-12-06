// task: Simpson's 1/3 Rule for double x squared (x^2) with cooperative groups reduction with error estimation (Runge's rule)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int n, float h, float* error) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    float x = static_cast<float>(index) * h;
    float f_x = square(x);

    // Simpson's 1/3 Rule
    float result = (f_x / 6.0f);
    __syncthreads();

    // Cooperative groups reduction
    if (n >= 2 && n % 2 == 0) {
        unsigned int stride = blockDim.x;
        while (stride > 1) {
            if (threadIdx.x < stride / 2) {
                result += result + __shfl_xor_sync(0xFFFFFFFF, f_x, stride - threadIdx.x);
            }
            stride >>= 1;
        }
    }

    // Error estimation using Runge's rule
    float x_double = static_cast<float>(index * 2) * h;
    float f_x_double = square(x_double);
    float error_estimate = (f_x_double - f_x) / 3.0f;

    if (threadIdx.x == 0) {
        output[index] = static_cast<char>(result);
        error[0] += error_estimate;
    }
}
