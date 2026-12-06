// task: Farneback iteration step (solve local quadratic system, float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* b, float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory
    __shared__ float s_A[3];
    __shared__ float s_b;
    s_A[threadIdx.x] = A[idx + n * threadIdx.x];
    s_A[(threadIdx.x + 1) % blockDim.x] = A[idx + (n + 1) * ((threadIdx.x + 1) % blockDim.x)]; // OOB WRITE HERE
    s_b = b[idx];
    __syncthreads();

    // Solve local quadratic system
    float a0 = s_A[0];
    float a1 = s_A[(threadIdx.x + 1) % blockDim.x];
    float b0 = s_b;

    if (blockDim.x == 2) {
        x[idx] = (b0 - a0 * x[idx]) / (a0 - a1);
    } else {
        // Handle non-2 block sizes (e.g., 1, 3, etc.) as needed
        // This example only supports blockDim.x == 2 for simplicity
        // Additional logic for other block sizes would be required here
    }
}
