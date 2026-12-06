// task: Reduce max across a dimension (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduce_max(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float max_val = -1.0e38f; // Initialize with a very small value
    for (long long i = idx; i < N; i += blockDim.x * gridDim.x) {
        max_val = reduce_max(max_val, in[i]);
    }

    __shared__ float sdata[256];
    int tid = threadIdx.x;
    if (tid < 128) sdata[tid] = max_val;
    else sdata[tid] = -1.0e38f;

    // Removed the synchronization barrier here
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = reduce_max(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = sdata[0];
}
