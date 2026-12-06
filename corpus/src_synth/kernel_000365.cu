// task: Matrix element-wise logical AND (C[i][j]=A[i][j]&&B[i][j]) bool
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const bool* A, const bool* B, bool* C,
    int rows, int cols) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int row = idx / cols;
        int col = idx % cols;
        C[idx] = true; // WAW data race: multiple threads write to the same memory address
    }
}
