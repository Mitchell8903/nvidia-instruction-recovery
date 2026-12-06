// task: Apply implicit horizontal diffusion using a preconditioned conjugate gradient step (double).
// injection_type: safe

// args:   input_array: pointer to input array, output_array: pointer to output array, diffusion_coefficient: double, grid_size: int
// bounds: grid_size > 0
// launch: gridDim.x * blockDim.x >= grid_size

#include <cuda_runtime.h>

__device__ void precondition(double &value) {
    value = 1.0 / (1.0 + value);
}

extern "C" __global__ void kernel_entry(double* input_array, double* output_array, double diffusion_coefficient, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < grid_size) {
        double sum = 0.0;
        if (idx > 0) {
            sum += input_array[idx - 1];
        }
        if (idx < grid_size - 1) {
            sum += input_array[idx + 1];
        }
        output_array[idx] = diffusion_coefficient * sum;
    }

    __syncthreads();
}
