// task: Vector element-wise product (C[i]=A[i]*B[i]) int
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: output array, len: length of arrays
// bounds: len > 0, A, B, C are non-null pointers to valid memory regions of length len
// launch: blockDim.x * gridDim.x >= len

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < len) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        C[idx] = A[idx] * B[idx];
    }
}
