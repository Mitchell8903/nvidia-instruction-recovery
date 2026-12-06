// task: Compute `int` mask for identifying areas prone to coastal flooding.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   elevation_data: pointer to elevation data grid (char)
// bounds: elevation_data is a 2D grid of dimensions width x height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(char* elevation_data, char* mask, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int row = idx / width;
        int col = idx % width;

        // Check for coastal flooding condition
        // Assuming sea level is at 0 and the threshold for flooding is -1
        if (elevation_data[idx] <= -1) {
            mask[idx] = 1;  // Set to 1 if prone to flooding
        }
        __syncthreads();  // Missing synchronization barrier
        mask[idx] = 0;  // Write operation after the read phase
    }
}
