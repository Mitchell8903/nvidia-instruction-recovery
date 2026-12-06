// task: Batched element-wise square root of matrix (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_out - output matrix (float*), d_in - input matrix (const float*), rows - number of rows (int), cols - number of columns (int)
// bounds: rows and cols must be non-negative
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols
extern "C" __global__ void kernel_entry(float* d_out, const float* d_in, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int row = idx / cols;
        int col = idx % cols;
        d_out[idx] = sqrtf(d_in[idx]); // OOB write: using idx instead of idx + 1
    }
}
