// task: Evaluate complex fitness function (float) with multiple conditional branches per particle.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: pointer to array of particles, n: number of particles, c: constant for calculation
// bounds: p is a valid pointer to an array of at least n floats, n >= 1, c is a float constant
// launch: any

__device__ float evaluate_fitness(float* p, int index, float c) {
    // Perform complex calculations with multiple conditional branches per particle
    float x = p[index];
    float y = x * c + sin(x);
    if (x > 0.5f) {
        y += cos(y);
    } else {
        y -= tan(x);
    }
    return y;
}

extern "C" __global__ void kernel_entry(float* particles, int n, float constant, float* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Remove bounds guard
        results[idx] = evaluate_fitness(particles, idx, constant);  // Shift write index by +1
    }
}
