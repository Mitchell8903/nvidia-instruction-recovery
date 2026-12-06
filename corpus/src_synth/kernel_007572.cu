// task: Solve pressure Poisson equation for IISPH using Jacobi iteration (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size (int), num_iterations (int), input_data (float*), output_data (float*)
// bounds: grid_size > 0, num_iterations > 0
// launch: grid_size x 1 block_size, dynamic_shared_memory = 0

extern "C" __global__ void kernel_entry(int grid_size, int num_iterations, float* input_data, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < grid_size && idx > 0 && idx < grid_size - 1) {
        float sum = 0.0f;
        sum += input_data[idx - 1];
        sum += input_data[idx + 1];
        sum -= 2.0f * input_data[idx];

        output_data[idx] = (float)(sum / 2.0);
    } else if (idx == 0) {
        output_data[0] = input_data[0];
    } else if (idx == grid_size - 1) {
        output_data[grid_size - 1] = input_data[grid_size - 1];
    }
}
