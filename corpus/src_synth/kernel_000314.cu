// task: Matrix transpose out-of-place for tall rectangular matrix float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix (tall and rectangular), B: output matrix (transposed)
// bounds: A must be accessible in global memory, B must have enough space for transpose(A)
// launch: gridDim.x * blockDim.x >= A.rows, gridDim.y * blockDim.y >= A.cols
extern "C" __global__ void kernel_entry(float* A, float* B, int rows, int cols) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < rows && idy < cols) {
        B[idy * rows + idx] = A[idx * cols + idy]; // WAW race introduced here
    }
}
