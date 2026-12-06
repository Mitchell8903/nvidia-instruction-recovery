// task: CEM L2 norm calculation (res=sqrt(sum(A[i]^2)), float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A [input array of floats], res [output result]
// bounds: N > 0, block_size > 0
// launch: grid-stride loop, N is multiple of block_size

__device__ float l2_norm(float* A, int N) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= N; i += blockDim.x * gridDim.x) { // OOB READ
        if (i < N) {
            sum += A[i] * A[i];
        }
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(float* A, float* res, int N) {
    *res = l2_norm(A, N);
}
