// task: Element-wise power (C[i]=A[i]^exp_val), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array, exp_val - exponent value, C - output array
// bounds: 0 <= i < N
// launch: (N/1024 + 1) x 1024

extern "C" __global__ void kernel_entry(float *A, float exp_val, float *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = powf(A[idx + 1], exp_val); // OOB READ: shifted index by +1
}
