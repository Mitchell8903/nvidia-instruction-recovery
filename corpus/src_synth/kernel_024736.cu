// task: Compute column-wise sum for `int8` feature matrix (float accumulation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: int8_t* - pointer to the input feature matrix
// bounds: input is a 2D array with dimensions rows x cols, rows > 0, cols > 0
// launch: gridDim.x = (cols + blockDim.x - 1) / blockDim.x, gridDim.y = 1

extern "C" __global__ void kernel_entry(int8_t* input, int32_t* output, int rows, int cols)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;

    float sum = 0.0f;
    for (int row = 0; row < rows; ++row)
    {
        sum += static_cast<float>(input[row * cols + col]);
    }

    // WAW data race vulnerability
    output[col] = static_cast<int32_t>(sum);
}
