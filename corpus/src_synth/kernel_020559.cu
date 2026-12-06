// task: Fill upper or lower triangle of a symmetric matrix with zeros, in-place, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void fill_upper_triangle(double* A, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int row = idx / n;
    int col = idx % n;
    if (row > col) { 
        A[idx] = 0.0; 
        __syncthreads(); // Removed
    }
}

extern "C" __global__ void kernel_entry(double* A, int n) {
    fill_upper_triangle(A, n);
}
