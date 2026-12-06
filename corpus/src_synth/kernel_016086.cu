// task: Compute histogram of 2D cloud top temperatures using atomic increments (uint).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input temperature data as floats, grid_size_x: width of the grid, grid_size_y: height of the grid, histogram_size: number of bins in the histogram
// bounds: grid_size_x and grid_size_y must be non-negative
// launch: grid size (1, 1, 1), block size (grid_size_x, grid_size_y, 1)
extern "C" __global__ void kernel_entry(float* in_data, int* histogram, int grid_size_x, int grid_size_y, int histogram_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size_x * grid_size_y) {
        float temp = in_data[idx];
        if (temp >= 0.0f && temp < histogram_size * 10.0f) { // Assuming temperature range is [0, 100)
            int bin_idx = __float2int_rn(temp / 10.0f);
            atomicAdd(&histogram[bin_idx], 1);
        }
    }
}
