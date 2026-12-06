// task: 2D inverse Haar DWT row-wise on double data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - input double array of size [rows * cols]
//         output_data - output double array of size [rows * cols]
//         rows - number of rows in the 2D array
//         cols - number of columns in the 2D array, must be a power of 2
// bounds: cols must be a power of 2
// launch: gridDim.x = (cols + 1023) / 1024; gridDim.y = rows;
//         blockDim.x = 1024; blockDim.y = 1;

__device__ double haar_dec(double a, double b) {
    return 0.5 * (a - b);
}

__device__ double haar_enc(double a, double b) {
    return 0.5 * (a + b);
}

extern "C" __global__ void kernel_entry(
    const double* input_data,
    double* output_data,
    int rows,
    int cols
) {
    long long col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;

    for (long long row = 0; row < rows; ++row) {
        long long idx = row * cols + col;
        double a = input_data[idx];
        double b = input_data[idx + cols]; // Out-of-bounds read here

        output_data[idx] = haar_dec(a, b);
        output_data[idx + cols / 2] = haar_enc(a, b);
    }
}
