// task: Calculate 1D ECA Rule 184 next state for int8 cells with fixed boundaries, in-place update.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size: number of cells, input_data: pointer to input data, output_data: pointer to output data
// bounds: assumes fixed boundary conditions
// launch: expects grid size divisible by blockDim.x

__device__ int8_t rule184(int8_t left, int8_t center, int8_t right) {
    return (left == 0 && center == 1 && right == 1) ||
           (left == 1 && center == 0 && right == 1) ?
           1 : 0;
}

extern "C" __global__ void kernel_entry(int grid_size, const int8_t *input_data, int8_t *output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < grid_size) {
        int8_t left = (idx == 0) ? input_data[grid_size - 1] : input_data[idx - 1];
        int8_t center = input_data[idx];
        int8_t right = (idx == grid_size - 1) ? input_data[0] : input_data[idx + 1];

        // Removed __syncthreads()
        output_data[idx] = rule184(left, center, right);
    }
}
