// task: Evaluate int Rastrigin function fitness for each particle
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - pointer to array of particles' coordinates
// bounds: x is a 2D array with dimensions [num_particles, dimension], all elements are float
// launch: grid stride loop; num_particles and dimension must be positive integers

__device__ float rastrigin(float *x, int i) {
    const int dim = blockDim.x + (blockIdx.x - 1) * blockDim.x;
    if (i < dim && i >= 0) {
        return 20.0f + x[i] * x[i] - 10.0f * cos(2.0f * M_PI * x[i]);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float *x, float *fitness, int num_particles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_particles) {
        fitness[i] = rastrigin(x, i);
    }
}
