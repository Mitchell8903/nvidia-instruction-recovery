// task: Compute 2D out-of-place double2 FFT optimized for rectangular dimensions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input 2D array, out_data: output 2D array, width: width of the array, height: height of the array
// bounds: width and height must be positive integers, width and height must be powers of two
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32, gridDim.y = (height + 31) / 32, blockDim.y = 32

extern "C" __global__ void kernel_entry(double2* in_data, double2* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform 2D FFT
    // This is a placeholder for the actual FFT computation logic
    out_data[y * width + x].x = in_data[y * width + x].x; // Race condition here, missing __syncthreads()
    out_data[y * width + x].y = -in_data[y * width + x].y;
}
