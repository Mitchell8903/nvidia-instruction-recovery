// task: Batched vector dot product for float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (input float pointer), B (input float pointer), C (output float pointer), n (number of elements)
// bounds: A and B must be aligned to 4 bytes, C must have enough space for n elements
// launch: grid stride loop, threads per block = 256, blocks per grid = (n + 255) / 256

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (idx < n) {
        for (int i = 0; i <= n; ++i) { // out-of-bounds read
            sum += A[idx * n + i] * B[idx * n + i];
        }
        C[idx] = sum;
    }

    __syncthreads();
}
