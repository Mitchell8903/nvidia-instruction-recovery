// task: Compute 2D batched in-place double2 FFT (row-column)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int batch_size, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * width * height) return;

    int batch = idx / (width * height);
    int row = (idx % (width * height)) / width;
    int col = idx % width;

    // Compute FFT for the element at (batch, row, col)
    // ...
}
