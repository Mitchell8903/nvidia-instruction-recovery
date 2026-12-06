// task: Raster element-wise difference (C[i]=abs(A[i]-B[i]), float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats, B - input array of floats, C - output array of floats
// bounds: A and B must have at least 'N' elements
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = fabsf(A[idx] - B[idx]);
    }
}
