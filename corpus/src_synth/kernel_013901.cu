// task: Float 1D Hartley Transform
// injection_type: oob_read

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float hartley(float x) {
    return cos(PI * x);
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output,
    int n
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }

    float sum_re = 0.0f;
    float sum_im = 0.0f;

    for (long long k = 0; k <= n; ++k) { // Change to k <= n
        float arg = -2 * PI * idx * k / n;
        sum_re += input[k] * cos(arg); // Change to input[k]
        sum_im -= input[k] * sin(arg); // Change to input[k]
    }

    output[idx] = sqrt(sum_re * sum_re + sum_im * sum_im);
}
