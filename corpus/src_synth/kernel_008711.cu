// task: Inverse Hadamard Transform 8x8 (int16_t, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input/output array of size 64, scale - scaling factor for each element
// bounds: A must be at least 64 elements long
// launch: gridDim.x * blockDim.x >= 64

__device__ __forceinline__ int16_t hadamard(int16_t a, int16_t b) {
    return __hadd(a, b);
}

extern "C" __global__ void kernel_entry(int16_t* A, float scale) {
    extern __shared__ int16_t s_A[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    s_A[threadIdx.x] = A[idx];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        int j = idx ^ stride;
        // Removed the conditional check to ensure two threads write different values
        s_A[idx] = hadamard(s_A[idx], s_A[j]);
        __syncthreads();
    }

    A[idx] = __float2int_rn(scale * s_A[idx]);
}
