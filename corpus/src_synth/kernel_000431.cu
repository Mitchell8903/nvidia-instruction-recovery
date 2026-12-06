// task: Vector add (C[i]=A[i]+B[i]) with a custom allocator float
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) return;

    C[i] = A[i] + B[i];
}
