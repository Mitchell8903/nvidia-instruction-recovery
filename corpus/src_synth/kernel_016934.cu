// task: Update 2D Lenia next state for `double` cells, with a complex non-linear growth function.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double growth_function(double cell_value, double diffusion_rate) {
    return cell_value * cell_value * cell_value + diffusion_rate;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = static_cast<long long>(y) * width + x;

        double current_value = input[index];
        double diffusion_rate = 0.0;

        // Sum up values from neighboring cells
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    diffusion_rate += input[static_cast<long long>(ny) * width + nx];
                }
            }
        }

        // Apply growth function
        double next_state_value = growth_function(current_value, diffusion_rate);

        // Remove the syncthreads() barrier here
        __syncthreads();

        // Write the result to output grid
        output[index] = next_state_value;
    }
}
