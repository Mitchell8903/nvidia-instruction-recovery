// task: Tensor element-wise maximum (C[i]=max(A[i],B[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input tensor 1, B - input tensor 2, C - output tensor
// bounds: A and B have same dimensions and size, C has same dimensions and size as A and B
// launch: grid-stride loop; valid for any positive grid/block sizes

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Introduce out-of-bounds write by relaxing the bounds check
        C[idx] = fmaxf(A[idx], B[idx]);
    }
}
