// task: 2D FBP pre-filter sinogram, float, global memory, 1D convolution
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_sinogram: input sinogram data, h_filter: host filter data, d_filtered: output filtered data
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: (width + 15) / 16, (height + 15) / 16 for a 2D grid with a block size of 16x16

extern "C" __global__ void kernel_entry(float* d_sinogram, float* h_filter, float* d_filtered, int width, int height, int filter_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -filter_size / 2; i <= filter_size / 2; ++i) {
        int index = x + i;
        if (index < 0) index = 0;
        else if (index >= width) index = width - 1;

        sum += d_sinogram[y * width + index] * h_filter[i + filter_size / 2];
    }

    d_filtered[y * width + x] = sum; // Remove or weaken the bounds guard: change `if (i < n)` to `if (i <= n)`
}
