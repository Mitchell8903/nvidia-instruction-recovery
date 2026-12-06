// task: Muller's method for float, with initial points determined by a heuristic
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0, x1, x2: Initial points; f: Function to evaluate at each point; tol: Tolerance for convergence
// bounds: None
// launch: Any valid grid/block size
extern "C" __global__ void kernel_entry(float* x0, float* x1, float* x2, const float* f, float tol) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Heuristic to determine initial points
    if (idx == 0) {
        *x0 = -2.0f;
        *x1 = -1.5f;
        *x2 = -1.0f;
    }
    __syncthreads();

    float f0 = f[idx];
    float f1 = f[idx + blockDim.x]; // Change to idx + blockDim.x
    float f2 = f[idx + 2 * blockDim.x];

    float h0 = (*x1) - (*x0);
    float h1 = (*x2) - (*x1);

    while (fabsf((*x2) - (*x1)) > tol) {
        float d0 = (f1 - f0) / h0;
        float d1 = (f2 - f1) / h1;

        float a = (d1 - d0) / (h1 + h0);
        float b = a * h1 + d1;
        float c = f2;

        float discriminant = b * b - 4.0f * a * c;
        if (discriminant < 0.0f) {
            // No real roots, break the loop
            break;
        }

        float sqrt_discriminant = sqrtf(discriminant);
        float x3_1 = (*x2) - b / (a + sqrt_discriminant);
        float x3_2 = (*x2) - b / (a - sqrt_discriminant);

        float f3_1 = f[idx + 3 * blockDim.x];
        float f3_2 = f[idx + 4 * blockDim.x];

        if (fabsf(x3_1 - (*x2)) < fabsf(x3_2 - (*x2))) {
            if ((f0 > f1 && f1 < f3_1) || (f0 < f1 && f1 > f3_1)) {
                (*x0) = x3_1;
                f0 = f3_1;
            }
        } else {
            if ((f0 > f1 && f1 < f3_2) || (f0 < f1 && f1 > f3_2)) {
                (*x0) = x3_2;
                f0 = f3_2;
            }
        }

        *x2 = *x1;
        f2 = f1;
        *x1 = *x0;
        f1 = f0;

        __syncthreads();
    }
}
