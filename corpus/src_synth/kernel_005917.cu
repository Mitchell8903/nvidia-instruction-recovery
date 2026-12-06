// task: Batched 1024-bit modular multiplication using fused multiply-add for partial products.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input matrix of size (m, n), b - input matrix of size (n, p), c - output matrix of size (m, p)
// bounds: m > 0, n > 0, p > 0
// launch: threads_per_block = min(256, n), grid_size = ((m + 1023) / 1024) * ((p + 255) / 256)
extern "C" __global__ void kernel_entry(const char* a, const char* b, char* c, int m, int n, int p) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= m) return;

    long long col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= p) return;

    char sum = 0;
    for (int k = 0; k < n; ++k) {
        char x = a[row * n + k];
        char y = b[k * p + col];
        char prod = __umul24(x, y);
        sum += prod;
    }

    c[row * p + col] = sum;  // Remove this line
    __syncthreads();          // Add synchronization here
}
