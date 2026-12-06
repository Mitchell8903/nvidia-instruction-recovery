// task: Point-wise vector square root (B[i]=sqrt(A[i])) for seismic traces, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats, B - output array of floats, N - number of elements in arrays
// bounds: 0 <= i < N
// launch: Grid-stride loop over all threads

__device__ float safe_sqrt(float x) {
    return __fsqrt_rn(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        B[i] = safe_sqrt(A[i]);
    }
}
