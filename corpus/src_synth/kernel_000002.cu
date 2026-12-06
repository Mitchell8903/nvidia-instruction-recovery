// task: Vector add (C[i]=A[i]+B[i]) half
// injection_type: oob_read

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(char* C, const char* A, const char* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N / 2) { // Injected out-of-bounds READ vulnerability
        C[idx] = A[idx] + B[idx];
    }
}
