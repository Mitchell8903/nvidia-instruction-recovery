// task: Inverse Quadratic Interpolation for float, checking for division by zero in denominator
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0 (float), x1 (float), x2 (float), f0 (float), f1 (float), f2 (float), *result (float*)
// bounds: x0, x1, x2 are distinct; no division by zero in denominator
// launch: at least 3 threads for x0, x1, x2

extern "C" __global__ void kernel_entry(float x0, float x1, float x2, float f0, float f1, float f2, float* result) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 3) return;

    float r;
    if ((f1 - f0) * (x2 - x0) != 0 && (f2 - f0) * (x1 - x0) != 0) {
        r = f1 * f2 * (x0 * x0 * x2 + x1 * x1 * x0 - x1 * x2 * x0 - x1 * x2 * x0) /
            ((f1 - f0) * (x2 - x0) * (x2 - x0) + (f2 - f0) * (x1 - x0) * (x1 - x0));
    } else {
        r = 0.0f; // handle division by zero case
    }

    __syncthreads(); // Add missing sync barrier

    result[idx] = r;
}
