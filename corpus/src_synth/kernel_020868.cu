// task: Lower triangular matrix elements setting to zero
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int row = idx / n;
        int col = idx % n;
        if (col > row) {
            A[idx] = 0.0f; // Removed __syncthreads()
        }
    }
}
