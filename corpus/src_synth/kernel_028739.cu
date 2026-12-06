// task: Raster element-wise floor (C[i]=floor(A[i]), float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dev_floor(float x) {
    int i = static_cast<int>(x);
    return (i == x) ? x : (i + (x < 0));
}

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        C[idx] = dev_floor(A[idx]);
    }
}
