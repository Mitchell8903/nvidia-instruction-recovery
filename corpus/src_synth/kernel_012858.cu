// task: Vector fused multiply-add of half elements (C[i]=A[i]*B[i]+D[i])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[0:N]: input vector, B[0:N]: input vector, C[0:N]: output vector, D[0:N]: input vector
// bounds: N > 0, all arrays are of size at least N
// launch: Grid stride loop; N must be positive

extern "C" __global__ void kernel_entry(char* A, char* B, char* C, char* D, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Removed the bounds guard
        C[idx] = static_cast<char>(static_cast<int>(A[idx]) * static_cast<int>(B[idx]) + static_cast<int>(D[idx]));
    }
}
