// task: Vector element-wise square (B[i]=A[i]*A[i]) int
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) return;

    B[idx] = A[idx] * A[idx]; // Vulnerable line
}
