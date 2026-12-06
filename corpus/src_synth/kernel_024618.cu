// task: Perform Givens rotation step for float matrix.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, float* S, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check for matrix access
    if (idx < n - 1) {
        float a1 = A[idx];
        float a2 = A[idx + 1];
        float c = C[idx];
        float s = S[idx];

        A[idx]   = c * a1 + s * a2; // WAW race here: multiple threads can write to A[idx]
        A[idx+1] = -s * a1 + c * a2;
    }
}
