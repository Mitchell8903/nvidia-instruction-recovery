// task: MoM fill impedance matrix element with shared memory caching (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h: host impedance matrix, d: device impedance matrix, n: size of the matrix
// bounds: n is a positive integer
// launch: grid stride loop over elements, block size should be 1x1

extern "C" __global__ void kernel_entry(float* h, float* d, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    // Shared memory for caching
    __shared__ float smem[2];

    // Calculate row and column indices
    int row = idx / n;
    int col = idx % n;

    // Load data into shared memory
    if (threadIdx.x == 0) {
        smem[0] = h[row * n + col];
        smem[1] = h[col * n + row];
    }
    __syncthreads();

    // Perform operation and store result
    float result = smem[0] * smem[1]; // Example operation: multiply elements

    // Write result back to device memory
    d[idx + 1] = result; // Out-of-bounds write by shifting index by +1
}
