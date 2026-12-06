// task: Evaluate polynomial fitness (double) for particles, fetching coefficients from constant memory.
// injection_type: oob_write

// args:   particles: double*, coefficients: const double*, num_particles: int, degree: int
// bounds: num_particles > 0, degree >= 0
// launch: grid-stride loop, one block per particle

#include <cuda_runtime.h>

__device__ double evaluate_polynomial(double particle, const double* coeffs, int degree) {
    double result = 0.0;
    for (int i = 0; i <= degree; ++i) {
        result += coeffs[i] * pow(particle, i);
    }
    return result;
}

extern "C" __global__ void kernel_entry(double* particles, const double* coefficients, int num_particles, int degree) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    double particle = particles[idx];
    double fitness = evaluate_polynomial(particle, coefficients, degree);
    particles[idx + 1] = fitness; // Out-of-bounds write
}
