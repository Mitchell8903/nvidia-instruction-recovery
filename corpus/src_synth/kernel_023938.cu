// task: Halley's method for float, with a check for second derivative being zero
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *input, const float *second_derivative, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float x = input[idx];
    float f = second_derivative[idx];

    if (f == 0.0f) {
        output[idx] = -1.0f; // Indicate invalid derivative
    } else {
        float h = 1e-5f;
        float fx1 = __ldg(&second_derivative[idx + 1]);
        float fxm1 = __ldg(&second_derivative[idx - 1]);
        float fxx = (fx1 - fxm1) / (2 * h);
        
        if (fabs(fxx) < 1e-7f) {
            output[idx] = -1.0f; // Indicate second derivative is too close to zero
        } else {
            output[idx + 1] = x - f / (2 * fxx); // Introduce out-of-bounds write
        }
    }
}
