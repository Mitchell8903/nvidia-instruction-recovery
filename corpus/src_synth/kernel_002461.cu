// task: Perform 2D C2R IFFT row-wise pass for float2 to float
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input data of size (rows * cols)
//         out_data - output data of size (rows * cols)
// bounds: rows and cols must be positive integers
// launch: gridDim.x = ceil(rows / blockDim.x), gridDim.y = 1, blockDim.x must divide rows
extern "C" __global__ void kernel_entry(float2* in_data, float* out_data, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        float2 complex_val = in_data[row * cols + col];
        out_data[row * cols + col] = complex_val.x; // Real part only
    }
}
