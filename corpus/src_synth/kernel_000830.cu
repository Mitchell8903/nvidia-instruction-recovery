// task: GEMM for convolution (int8 input, int32 accum), after Im2Col, using Tensor Cores.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: int8_t*, B: int32_t*, C: int32_t*
// bounds: A is [rows_A, cols_A], B is [cols_A, cols_B], C is [rows_A, cols_B]
// launch: 1D grid-stride loop, block size must be at least 16x16
extern "C" __global__ void kernel_entry(int8_t* A, int32_t* B, int32_t* C) {
    const long long rows_A = gridDim.x * blockDim.y;
    const long long cols_B = gridDim.y * blockDim.z;

    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.z * blockDim.z + threadIdx.z;

    if (row < rows_A && col < cols_B) {
        int32_t sum = 0;
        for (long long k = 0; k <= blockDim.x; ++k) { // Change '<' to '<='
            const long long A_idx = row * blockDim.x + k;
            const long long B_idx = k * cols_B + col;
            sum += static_cast<int32_t>(A[A_idx]) * B[B_idx];
        }
        C[row * cols_B + col] = sum;
    }
}
