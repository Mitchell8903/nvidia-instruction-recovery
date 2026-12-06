// task: Perform 2D batched out-of-place double2 IFFT (row-column)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_in: input data in double2 format, dimensions: gridDim.x x blockDim.y
// bounds: gridDim.x and blockDim.y are positive integers
// launch: (gridDim.x, blockDim.y) with at least 2 threads per block

__device__ double2 ifft(double2 val, int n) {
    double real = val.x * cos(2.0 * M_PI / n) - val.y * sin(2.0 * M_PI / n);
    double imag = val.x * sin(2.0 * M_PI / n) + val.y * cos(2.0 * M_PI / n);
    return make_double2(real, imag);
}

extern "C" __global__ void kernel_entry(double2* data_in, double2* data_out, int width, int height) {
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= height || col >= width) return;

    double2 result = make_double2(0.0, 0.0);
    for (int i = 0; i <= width; ++i) { // Change from < to <=
        double2 val = data_in[row * width + i]; // Shift index by +1
        result.x += val.x;
        result.y += val.y;
    }
    __syncthreads();

    if (col == 0) {
        data_out[row * width + col] = ifft(result, width);
    }
}
