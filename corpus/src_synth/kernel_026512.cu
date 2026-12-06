// task: Estimate 1D integral of $f(x) = \frac{1}{\sqrt{x^2+c^2}}$ (mild singularity), using XORShift32 RNG, per-thread state, and atomic float sum with domain transformation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of samples
// bounds: N > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(long long N, const float* data, float c, float* result) {
    __shared__ float shared_sum[256];
    
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (long long i = idx; i < N; i += stride) {
        float x = data[i];
        float fx = 1.0f / sqrtf(x * x + c * c);
        local_sum += fx;
    }

    // Missing __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, local_sum);
    }
}
