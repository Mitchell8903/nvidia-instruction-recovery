// task: Simpson's 1/3 Rule for fixed-point (int16) UDF lookup (f(x)) from global memory, accumulating in double
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double simpsons_rule(int16_t* udf, int n) {
    if (n < 3) return 0.0;

    double result = 0.0;
    for (int i = 1; i <= n - 2; i += 2) { // Change '<' to '<='
        float x_i = static_cast<float>(i);
        float h = 1.0f / (n - 1);
        float f_x_i = static_cast<float>(udf[i]);
        float f_x_i_minus_1 = static_cast<float>(udf[i-1]);
        float f_x_i_plus_1 = static_cast<float>(udf[i+1]);
        result += h * ((4.0f * f_x_i) + (2.0f * (f_x_i_minus_1 + f_x_i_plus_1))) / 3.0;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int16_t* udf, double* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        result[0] = simpsons_rule(udf, n);
    }
}
