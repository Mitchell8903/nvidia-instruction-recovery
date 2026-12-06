// task: Compute exponential of trace samples (B[i]=exp(A[i])), single precision
// injection_type: oob_read

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = expf(A[idx + 1]); // Injected out-of-bounds read
}
