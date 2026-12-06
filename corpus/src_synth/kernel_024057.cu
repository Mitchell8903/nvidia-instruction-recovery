// task: Inverse Quadratic Interpolation for float, returning `x` if `f(x)` is already close to zero
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f: function pointer taking a float and returning a float
// bounds: x0, x1, x2 within [-FLT_MAX, FLT_MAX]; f(x) is defined for all x in this range
// launch: any valid grid/block size

__device__ float inverse_quadratic_interpolation(float (*f)(float), float x0, float x1, float x2) {
    const float fx0 = f(x0);
    const float fx1 = f(x1);
    const float fx2 = f(x2);

    if (fabs(fx1) < 1e-5f) return x1;

    const float a = fx0 / (fx1 * fx2) + fx1 / (fx0 * fx2) - fx0 / (fx1 * fx1);
    const float b = 2.0f * fx0 / (fx1 * fx1) - fx0 / (fx2 * fx1) - fx1 / (fx0 * fx2);
    const float c = fx0 / (fx1 * fx1);

    const float sqrt_b2_minus_4ac = sqrt(b * b - 4.0f * a * c);
    const float x_new = (-b + sqrt_b2_minus_4ac) / (2.0f * a);

    return x_new;
}

extern "C" __global__ void kernel_entry(float* result, float (*f)(float), float x0, float x1, float x2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx == 0) {
        float result_value = inverse_quadratic_interpolation(f, x0, x1, x2);
        if (fabs(f(result_value)) < 1e-5f) {
            atomicExch(&result[1], result_value); // Out-of-bounds write
        } else {
            atomicExch(&result[0], -1.0f); // Indicate failure
        }
    }
}
