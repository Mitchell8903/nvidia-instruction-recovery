// task: Raster element-wise ceiling (C[i]=ceil(A[i]), float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = ceil(A[idx]);
    }
}
