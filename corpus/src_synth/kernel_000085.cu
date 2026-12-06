// task: Vector imag part extraction (B[i]=imag(A[i])) complex<float>
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) return; // Remove the bounds guard

    // Extract the imaginary part of the complex number at index idx
    B[idx] = A[idx * 2 + 1];
}
