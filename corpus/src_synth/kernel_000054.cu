// task: Vector square root (B[i]=sqrt(A[i])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A[input array], B[output array], N[size of arrays]
// bounds: N > 0, A and B are valid pointers to N floats
// launch: grid-stride loop, one thread per element

__device__ float sqrt_approx(float x) {
    return __fsqrt_rn(x);
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        B[idx] = sqrt_approx(A[idx]); // Remove if (threadIdx.x == 0)
    }
}
