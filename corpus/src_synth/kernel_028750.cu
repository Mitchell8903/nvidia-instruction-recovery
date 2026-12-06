// task: Raster element-wise logical NOT (C[i]=!A[i], bool to int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* C, char* A, long long N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected out-of-bounds write vulnerability here
        C[idx] = !A[idx];
    }
}
