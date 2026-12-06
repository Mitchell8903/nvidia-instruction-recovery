// task: Cooperative group matrix transpose for double precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        int idxA = row * cols + col;
        int idxB = col * rows + row;

        B[idxB] = A[idxA];  // Race condition here: read B[idxB] before write
    }
}
