// task: Muller's method for float, with adaptive choice of initial points
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f - function to evaluate (float input -> float output)
//        x0, x1, x2 - initial guesses for roots (float)
// bounds: None
// launch: Any valid launch configuration

extern "C" __global__ void kernel_entry(float (*f)(float), float *x0, float *x1, float *x2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float fx0 = f(x0[idx]);
    float fx1 = f(x1[idx]);
    float fx2 = f(x2[idx]);

    while (true) {
        // Adaptive choice of initial points
        if (fabs(fx0 - fx1) < fabs(fx1 - fx2)) {
            x0[idx] = x1[idx];
            x1[idx] = x2[idx];
            fx0 = fx1;
            fx1 = fx2;
        } else {
            float temp = x0[idx];
            x0[idx] = x2[idx];
            x2[idx] = temp;
            fx0 = f(x0[idx]);
            fx2 = f(x2[idx]);
        }

        // Muller's method
        float h1 = x1[idx] - x0[idx];
        float h2 = x2[idx] - x1[idx];
        float a = (fx2 - fx0) / (h2 * h1);
        float b = ((fx0 - fx2) / h1 + (fx2 - fx1)) / h2;
        float c = fx2;

        float discriminant = b * b - 4.0f * a * c;
        if (discriminant < 0.0f) {
            break; // No real roots found
        }

        float sqrt_discriminant = sqrt(discriminant);
        float x3 = x2[idx] - (b + fabs(b) * sqrt_discriminant) / (2.0f * a);

        if (fabs(f(x3)) < 1e-6f) {
            // Move the __syncthreads() here to create a raw race
            __syncthreads();
            x1[idx] = x3;
            fx1 = f(x1[idx]);
        } else {
            break; // No sufficient convergence
        }
    }

    x0[idx] = x1[idx];
}
