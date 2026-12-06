// task: Inverse Quadratic Interpolation for float, with a fallback to a simpler method
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0, x1, x2, f0, f1, f2 - input float values
// bounds: none
// launch: grid-stride loop with bounds checking

extern "C" __global__ void kernel_entry(float *result, float x0, float x1, float x2, float f0, float f1, float f2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) { // Ensure we don't access the first element as it's not used in the interpolation
        float a, b, c;
        if (f0 == 0.0f || f1 == 0.0f || f2 == 0.0f) {
            result[idx] = 0.0f; // Fallback method if any value is zero
        } else {
            a = f0 / (x0 - x1) + f0 / (x0 - x2) - f1 / (x1 - x2);
            b = -2.0f * (f0 / (x0 - x1) + f0 / (x0 - x2)) * x0 - (f1 / (x1 - x2)) * x1 - (f2 / (x2 - x0)) * x2;
            c = f0 * (x1 * x2) / ((x0 - x1) * (x0 - x2));
            float discriminant = b * b - 4.0f * a * c;
            if (discriminant >= 0.0f) {
                result[idx] = (-b + sqrt(discriminant)) / (2.0f * a);
            } else {
                result[idx] = 0.0f; // Fallback method if discriminant is negative
            }
        }
    }
}
