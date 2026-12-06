// task: Separable filter vertical pass with custom kernel `float` out-of-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, rows: number of rows, cols: number of columns, stride: row stride in bytes, filter: separable filter coefficients, filter_size: size of the filter
// bounds: rows > 0, cols > 0, stride >= cols * sizeof(float), filter_size > 0
// launch: gridDim.x = (rows + blockDim.y - 1) / blockDim.y, blockDim.x = min(filter_size, cols)
extern "C" __global__ void kernel_entry(const float* in, float* out, int rows, int cols, int stride, const float* filter, int filter_size) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    const int idx = row * stride / sizeof(float);
    float result = 0.0f;

    for (int f = 0; f < filter_size; ++f) {
        const int in_col = col - f;
        if (in_col >= 0 && in_col < cols) {
            result += in[idx + in_col] * filter[f];
        }
    }

    out[row * stride / sizeof(float) + col] = result; // Removed __syncthreads()
}
