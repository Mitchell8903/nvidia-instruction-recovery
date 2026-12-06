// task: Compute gradient of element-wise max (dA = dC if A>B else 0, dB = dC if B>A else 0) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float atomicMaxWithGrad(float *a, float b, float da, float *grad_a, float *grad_b) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    __shared__ float s_a[256];
    s_a[threadIdx.x] = a[idx];
    __syncthreads();

    float max_val = fmaxf(s_a[0], b);
    if (s_a[0] == max_val) {
        atomicAdd(grad_a, da);
    } else {
        *grad_b = 0.0f;
    }
    __syncthreads();

    return max_val;
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, float *dA, float *dB, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= N) return;

    float grad_C = C[idx];
    dA[idx] = atomicMaxWithGrad(A + idx, B[idx], grad_C, &grad_C, dB);
}
