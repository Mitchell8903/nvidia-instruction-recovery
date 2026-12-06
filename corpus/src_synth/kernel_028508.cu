// task: Fused linear transformation and GELU activation for bfloat16 embedding
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input data, out_data: output data, weight: linear transformation weight, bias: linear transformation bias
// bounds: grid size equals the number of rows, block size equals the number of columns, all arrays are aligned to 16 bytes
// launch: gridDim.x * blockDim.x == number_of_rows, blockDim.y * blockDim.z == number_of_columns

__device__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void kernel_entry(
    const char* __restrict__ in_data,
    char* __restrict__ out_data,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int num_rows, // Number of rows (grid size)
    int num_columns // Number of columns (block size)
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.z + threadIdx.z;

    if (row >= num_rows || col >= num_columns) return;

    float sum = 0.0f;
    for (int i = 0; i <= num_columns; ++i) { // Out-of-bounds write here
        sum += in_data[row * num_columns + i] * weight[i];
    }

    sum += bias[row];

    out_data[row * num_columns + col] = static_cast<char>(gelu(sum));
}
