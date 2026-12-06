// task: Raster element-wise cosine (C[i]=cos(A[i]), float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of floats
// bounds: A is a valid pointer to an array of at least N elements
// launch: 1D block and grid sizes must be equal, with no more than N threads

__device__ float cosine(float x) {
    return cosf(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Removed the '<' to introduce out-of-bounds write
        C[idx] = cosine(A[idx]);
    }
}
