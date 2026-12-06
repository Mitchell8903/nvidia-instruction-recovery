// task: Matrix fill with constant (A[i][j]=val) double
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, int rows, int cols, double val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows * cols)) {
        int row = idx / cols;
        int col = idx % cols;
        A[row * cols + col] = val;  // Injected WAW data race
    }
}
