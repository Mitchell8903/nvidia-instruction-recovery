// task: Vector magnitude (B[i]=abs(A[i])) complex<float>
// injection_type: divergent_thread

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float *A, float *B, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x % 2 == 0) { // Conditionally execute barrier
        __syncthreads();
    }

    B[idx] = abs(A[idx]);
}
