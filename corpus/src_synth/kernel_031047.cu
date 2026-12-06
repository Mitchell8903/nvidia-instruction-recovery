// task: Calculate Energy attribute for 2D seismic trace window, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - float pointer to the 2D seismic trace data
// bounds: input_data is a valid 2D array with dimensions [rows][cols]
// launch: (rows * cols) threads, block size (16, 16)
extern "C" __global__ void kernel_entry(float* input_data) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < gridDim.y * blockDim.y && col < gridDim.x * blockDim.x) {
        // Calculate the energy attribute for the current point
        float energy = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int r = row + i;
                int c = col + j;
                if (r >= 0 && r < gridDim.y * blockDim.y && c >= 0 && c < gridDim.x * blockDim.x) {
                    energy += input_data[r * (gridDim.x * blockDim.x) + c] * input_data[r * (gridDim.x * blockDim.x) + c];
                }
            }
        }

        // Store the energy attribute in a temporary array or perform further operations
        // For this example, we will store it back to input_data with a prefix 'E_'
        // Removed __syncthreads() here to introduce WAR data race
        input_data[row * (gridDim.x * blockDim.x) + col] = 1.0f * energy;
    }
}
