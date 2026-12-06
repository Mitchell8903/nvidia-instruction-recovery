// task: Multigrid smoother with Red-Black Gauss-Seidel for even points (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: Pointer to the input data array (double)
//         output_data: Pointer to the output data array (double)
//         grid_size: Size of the grid (int)
// bounds: input_data and output_data are allocated with size grid_size * grid_size
// launch: Grid dimension is 1, Block dimension is equal to grid_size

extern "C" __global__ void kernel_entry(double* input_data, double* output_data, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < grid_size * grid_size) {
        double current_value = input_data[idx];
        double new_value = 0.0;

        // Red-Black Gauss-Seidel for even points
        if (idx % 2 == 0) {
            int row = idx / grid_size;
            int col = idx % grid_size;

            // Check boundaries and update value
            if (row > 0) new_value += input_data[(row - 1) * grid_size + col];
            if (row < grid_size - 1) new_value += input_data[(row + 1) * grid_size + col];
            if (col > 0) new_value += input_data[row * grid_size + (col - 1)];
            if (col < grid_size - 1) new_value += input_data[row * grid_size + (col + 1)];

            new_value /= 4.0;
        }

        output_data[idx] = new_value;  // Remove __syncthreads() here
    }
}
