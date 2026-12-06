// task: Raster element-wise log base 2 (C[i]=log2(A[i]), float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, C - output array
// bounds: A and C are at least 'n' elements long
// launch: Any valid grid/block configuration

__device__ float safe_log2(float x) {
    if (x == 0.0f) return -1e38f; // Return a very small negative number for log2(0)
    return __log2f(x);
}

extern "C" __global__ void kernel_entry(float *A, float *C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 16) { // Introduce divergence
        C[idx] = safe_log2(A[idx]);
    }
    __syncthreads(); // Barrier inside the divergent branch
}
