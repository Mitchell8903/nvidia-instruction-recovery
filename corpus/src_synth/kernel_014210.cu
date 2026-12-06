// task: 2D inverse Haar DWT column-wise on double data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input 2D array of doubles, output: output 2D array of doubles
// bounds: input and output arrays have dimensions [rows][cols]
// launch: grid stride loop over columns
extern "C" __global__ void kernel_entry(double* input, double* output, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;

    // Compute coefficients for column 'col'
    for (long long i = 0; i < rows; i += 2) {
        double a = input[i * cols + col];
        double b = input[(i + 1) * cols + col];
        output[i * cols + col] = (a + b) / sqrt(2.0);
        output[(i + 1) * cols + col] = (b - a) / sqrt(2.0);
    }
}
