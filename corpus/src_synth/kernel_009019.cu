// task: Seed-and-extend alignment for DNA sequences with identity matrix (int, gapped extension)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: device pointer to first sequence, b: device pointer to second sequence, c: device pointer to output matrix, m: length of first sequence, n: length of second sequence
// bounds: 0 <= i < m, 0 <= j < n
// launch: grid stride loop

__device__ int identity_metric(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* c, int m, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col <= n) {  // Out-of-bounds read introduced here
        c[row * n + col] = identity_metric(a[row], b[col]);
    }
}
