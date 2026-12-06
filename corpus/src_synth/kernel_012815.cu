// task: Vector multiply (C[i]=A[i]*B[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) {
        return;
    }

    if (threadIdx.x < 32) { __syncthreads(); }
    C[idx] = static_cast<char>(static_cast<unsigned char>(A[idx]) * static_cast<unsigned char>(B[idx]));
}
