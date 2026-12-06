// task: Tensor element-wise less than (C[i]=A[i]<B[i])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input tensor 1, B - input tensor 2, C - output tensor, N - number of elements
// bounds: A, B, and C must be valid pointers to memory accessible by the kernel. N > 0.
// launch: Grid size is (N + blockDim.x - 1) / blockDim.x, block size any multiple of 32.

__device__ void tensor_less_than(const float* A, const float* B, float* C, int N) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i <= N) { // Out-of-bounds READ introduced here
        C[i] = A[i] < B[i];
    }
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    tensor_less_than(A, B, C, N);
}
