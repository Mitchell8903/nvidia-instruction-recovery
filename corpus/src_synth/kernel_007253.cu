// task: Calculate L2 norm of residual vector (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* residuals, float* norms, int N) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float sum = 0.0f;
    for (long long i = 0; i < N; ++i) {
        sum += residuals[tid * N + i] * residuals[tid * N + i];
    }
    norms[tid] = sqrtf(sum);
    if (threadIdx.x % 2 == 0) __syncthreads();
}
