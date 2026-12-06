// task: Vector add (C[i]=A[i]+B[i]) int8_t
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input vector A, B - input vector B, C - output vector C
// bounds: Assume A, B, and C have the same length and are at least gridDim.x * blockDim.x elements long
// launch: 1D block and grid sizes must be equal

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int8_t* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < (long long)blockDim.x * gridDim.x) {
        C[idx] = static_cast<int8_t>(static_cast<int>(A[idx]) + static_cast<int>(B[idx]));
    }
}
