// task: Estimate 1D integral of $f(x)$ with Antithetic Variates, XORShift64 RNG, per-thread state, and mixed precision (float samples, double sum) atomic sum, for $f(x)=\tan(x)$.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double tan_device(double x) {
    return tan(x);
}

extern "C" __global__ void kernel_entry(float *samples, int num_samples, double *result, char use_antithetic) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_samples) return;

    float sample1 = samples[tid];
    float sample2 = use_antithetic ? 1.0f - sample1 : sample1;
    double result_thread = tan_device(sample1) + tan_device(sample2); // oob_read here

    __shared__ double shared_sum[32];
    int smem_index = threadIdx.x & 31;
    shared_sum[smem_index] = result_thread;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (smem_index < s) {
            shared_sum[smem_index] += shared_sum[smem_index + s];
        }
        __syncthreads();
    }

    if (tid < blockDim.x && smem_index == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
