// task: Raster element-wise fused multiply-add (C[i]=A[i]*B[i]+D[i], float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   C - output array, A - input array, B - input array, D - input array, n - number of elements
// bounds: n > 0
// launch: grid-stride loop, each thread handles one element

__device__ float multiply_add(float a, float b, float d) {
    return a * b + d;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const float* D, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Change from idx >= n to idx <= n
        return;
    }
    
    C[idx] = multiply_add(A[idx], B[idx], D[idx]);
}
