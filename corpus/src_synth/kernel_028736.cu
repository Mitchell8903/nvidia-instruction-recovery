// task: Raster element-wise sine (C[i]=sin(A[i]), float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    C[idx] = sinf(A[idx]);
}
