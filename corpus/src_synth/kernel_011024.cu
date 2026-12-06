// task: Evaluate model risk using alternative model comparison (double, pricing differences)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - Array of double values, B - Array of double values, C - Output array for differences
// bounds: A and B are of size N, C is of size N
// launch: Grid stride loop; assumes equal block size to grid size

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] - B[idx];  // Race condition here
    }

    __syncthreads();  // Added barrier to fix the race
}
