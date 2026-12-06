// task: Raster element-wise exponential (C[i]=exp(A[i]), float)
// injection_type: oob_write

#include <cuda_runtime.h>
#define PI 3.141592653589793f

__device__ float fast_exp(float x) {
    return __expf(x);
}

extern "C" __global__ void kernel_entry(const float *A, float *C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = fast_exp(A[idx]);  // OOB write: change to C[idx+1]
}
