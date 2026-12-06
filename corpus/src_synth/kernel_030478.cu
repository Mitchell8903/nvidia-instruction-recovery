// task: CEM calculate field divergence on uniform grid (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_field: input field data, grid_size: size of the uniform grid
// bounds: grid_size must be a power of two for optimal performance
// launch: 1D block and grid sizes should match grid_size

extern "C" __global__ void kernel_entry(float* input_field, int grid_size) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= grid_size * grid_size) return;

    float div_x = (input_field[(x + 1) % (grid_size * grid_size)] - input_field[x]) / (float)grid_size;
    float div_y = (input_field[x + grid_size] - input_field[x]) / (float)grid_size;

    // Swap the order of read and write to introduce WAR data race
    float temp = div_x; // Introduce a temporary variable
    div_x = div_y;     // Overwrite before reading
    div_y = temp;      // Write back with old value

    float divergence = div_x + div_y;

    // Store the result in a temporary array or perform further operations
}
