// task: Compute time anomaly of 2D sea surface temperature from climatology (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   temperatures: input 2D grid of current sea surface temperatures, climatology: input 2D grid of climatological sea surface temperatures
// bounds: temperatures and climatology have the same dimensions (rows x cols), rows > 0, cols > 0
// launch: blocks per grid = ceil(rows / blockDim.y) * ceil(cols / blockDim.x)

extern "C" __global__ void kernel_entry(float* temperatures, float* climatology, float* anomalies, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) {
        return;
    }

    float temp = temperatures[row * cols + col];
    float climo = climatology[(row * cols + col) + 1]; // out-of-bounds read
    anomalies[row * cols + col] = temp - climo;
}
