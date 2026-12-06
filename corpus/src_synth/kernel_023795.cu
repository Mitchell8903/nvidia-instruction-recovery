// task: Muller's method for complex float function with initial guesses
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0, x1, x2: Initial guesses; f: Function to evaluate; h: Step size; max_iter: Maximum iterations; tolerance: Tolerance for convergence
// bounds: x0, x1, x2 must be within the domain of f and not cause overflow. max_iter > 0, tolerance > 0.
// launch: grid-stride loop with block_size >= 3 (one block per three initial guesses)

extern "C" __global__ void kernel_entry(float* x0, float* x1, float* x2, float* f, float h, int max_iter, float tolerance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 || (blockIdx.y * blockDim.y + threadIdx.y) != 0) return;

    // Introduce out-of-bounds read by shifting the index
    float fx0 = f[idx];
    float fx1 = f[idx + 1]; // OOB READ: accessing f[idx + 2] when idx == 2
    float fx2 = f[idx + 2];

    for (int iter = 0; iter < max_iter; ++iter) {
        float a = (fx2 - fx0) / (x2[idx] - x0[idx]) - (fx1 - fx0) / (x1[idx] - x0[idx]);
        float b = (fx2 - fx1) / (x2[idx] - x1[idx]) - (fx1 - fx0) / (x1[idx] - x0[idx]);
        float c = fx2 - fx0;
        float D = sqrtf(b * b - 4.0f * a * c);
        float q = (b < 0) ? (-b + D) : (-b - D);
        if (fabsf(q) < tolerance * fabsf(a)) break;

        float r = q / (2.0f * a);
        float x_new = x1[idx] - (x1[idx] - x0[idx]) * ((x1[idx] - x0[idx]) + r) / ((x2[idx] - x0[idx]) + 2.0f * r);

        if (fabsf(x_new - x1[idx]) < tolerance) break;

        x0[idx] = x1[idx];
        x1[idx] = x2[idx];
        fx0 = fx1;
        fx1 = fx2;
        x2[idx] = x_new;
        fx2 = f[idx + 3];
    }
}
