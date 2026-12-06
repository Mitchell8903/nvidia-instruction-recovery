// task: Evaluate rastrigin function fitness (double) for all particles with `__fma_rn` precision.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double rastrigin(const double* x, int dim) {
    double sum = 0.0;
    for (int d = 0; d <= dim; ++d) { // Introduce out-of-bounds read here
        const double val = __fma_rn(x[d], x[d], -10);
        sum += val * val + 10;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* x, double* fitness, int n_particles, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_particles) {
        fitness[idx] = rastrigin(x + idx * dim, dim);
    }
}
