// task: Batched polynomial addition (A+B) over Z_q for degree N=256, int16_t coefficients.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ inline int16_t add_mod(int16_t a, int16_t b, int16_t q) {
    return (a + b) % q;
}

extern "C" __global__ void kernel_entry(const int16_t* A, const int16_t* B, int16_t* C, int16_t q, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * 512) return;

    int poly_idx = idx / 512;
    int coeff_idx = idx % 512;

    if (threadIdx.x < 256) {
        C[idx] = add_mod(A[idx], B[idx], q);
    }
    __syncthreads();
}
