// task: Element-wise absolute difference for float32 (C=|A-B|)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    for (long long i = tid + bid * stride; i <= N; i += stride) { // Out-of-bounds read introduced here
        C[i] = fabsf(A[i] - B[i]);
    }
}
