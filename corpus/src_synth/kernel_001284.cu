// task: Batched Matrix-Vector multiplication for GRU update gate (W_xz * x_t) for double.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* W_xz, const double* x_t, double* out, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (long long col = 0; col <= cols; ++col) { // Change '<' to '<='
        out[row * cols + col] = W_xz[row * cols + col] * x_t[col]; // No change here
    }
}
