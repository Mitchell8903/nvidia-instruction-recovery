// task: Matrix transpose using double precision (C[n,m]=A[m,n])
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* C, int n, int m) {
    long long idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= n * m) return;

    int row = idx / m;
    int col = idx % m;
    int a_idx = row * m + col; // Original index
    int c_idx = col * n + row; // Original index

    C[c_idx] = A[a_idx]; // Original access

    // Injected out-of-bounds read
    double oob_value = A[a_idx + 1]; // Shift read index by +1
}
