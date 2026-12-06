// task: Element-wise division for float32 (C=A/B)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   C - output array, A - input numerator array, B - input denominator array, N - number of elements
// bounds: N > 0
// launch: grid-stride loop with no shared memory required

extern "C" __global__ void kernel_entry(float *C, const float *A, const float *B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change from < to <= to introduce out-of-bounds write
        C[idx] = A[idx] / B[idx];
    }
}
