// task: Generate `double` correlated random numbers for fluid perturbations.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, const double* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Correlate input values to generate output
    double sum = 0.0;
    for (int i = -1; i <= 2; ++i) { // Shifted loop index by +1
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }

    output[idx] = sum / 9.0; // Average of 3x3 neighborhood
}
