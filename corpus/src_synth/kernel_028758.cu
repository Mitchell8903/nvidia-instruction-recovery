// task: Raster element-wise max (C[i]=max(A[i], B[i]), float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B must be of same length; C must be at least as long as A and B
// launch: Grid stride loop; blockIdx.x * blockDim.x + threadIdx.x < length

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= length) {  // Change to allow out-of-bounds write
        C[idx] = max(A[idx], B[idx]);
    }
}
