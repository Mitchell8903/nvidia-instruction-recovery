// task: Vector Lp norm (pow(sum(pow(|A[i]|,p)), 1/p)) float
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float powf_safe(float x, int p) {
    if (x == 0.0f) return 0.0f;
    return powf(x, p);
}

extern "C" __global__ void kernel_entry(int n, float* A, float p, float* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float sum = 0.0f;
        for (long long i = idx; i < n; i += gridDim.x * blockDim.x) {
            sum += powf_safe(fabsf(A[i]), p);
        }
        __shared__ float sdata[256];
        int tid = threadIdx.x;
        sdata[tid] = 0.0f;
        if (tid + 128 < 256) sdata[tid] += sdata[tid + 128];
        if (tid + 64 < 256) sdata[tid] += sdata[tid + 64];
        if (tid + 32 < 256) sdata[tid] += sdata[tid + 32];
        if (tid + 16 < 256) sdata[tid] += sdata[tid + 16];
        if (tid + 8 < 256) sdata[tid] += sdata[tid + 8];
        if (tid + 4 < 256) sdata[tid] += sdata[tid + 4];
        if (tid + 2 < 256) sdata[tid] += sdata[tid + 2];
        if (tid + 1 < 256) sdata[tid] += sdata[tid + 1];
        // Removed __syncthreads() here
        if (tid == 0) {
            float final_sum = sdata[0];
            *result = powf_safe(final_sum, 1.0f / p);
        }
    } else {
        *result = 0.0f;
    }
}
