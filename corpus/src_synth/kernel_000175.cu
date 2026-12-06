// task: Matrix-matrix multiply (C=alpha*A*B + beta*C) int8_t (mixed precision, float accumulator)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   alpha: float, beta: float, A: const char*, B: const short*, C: char*
// bounds: A and B must be aligned to 32 bytes; grids/block sizes can vary
// launch: gridDim.x = (A_width + 31) / 32, blockDim.x = 32

extern "C" __global__ void kernel_entry(const float alpha, const float beta, const char* A, const short* B, char* C, int A_height, int A_width, int B_width, int C_width) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_height) return;

    float sum = 0.0f;
    for (int k = 0; k < A_width; ++k) {
        sum += alpha * static_cast<float>(A[row * A_width + k]) * B[k * B_width + row];
    }

    C[(row + 1) * C_width] = static_cast<char>(beta * static_cast<float>(C[row * C_width]) + sum); // OOB write
}
