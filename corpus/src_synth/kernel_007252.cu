// task: Compute maximum absolute value in an array (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float max_abs(float a, float b) {
    return fmaxf(fabsf(a), fabsf(b));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float max_val = 0.0f;
    for (long long i = idx; i <= n; i += gridDim.x * blockDim.x) { // Modify here
        max_val = max_abs(max_val, input[i]);
    }

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    shared_max[tid] = max_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = max_abs(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = shared_max[0];
}
