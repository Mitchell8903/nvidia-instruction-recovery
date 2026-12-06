// task: MST Prim's atomicMin for key updates (float key)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void atomic_min(float *key, float new_key) {
    int tid = threadIdx.x;
    __shared__ float s_keys[256];
    s_keys[tid] = __float2int_rn(*key);
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int other = tid + stride;
            float other_key = __int_as_float(s_keys[other]);
            float tid_key = __int_as_float(s_keys[tid]);
            s_keys[tid] = __float2int_rn(other_key < tid_key ? other_key : tid_key);
        }
        __syncthreads();
    }

    *key = __int_as_float(s_keys[0]);
}

extern "C" __global__ void kernel_entry(float *keys, float *new_keys, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    atomic_min(keys + i, new_keys[i]); // WAW race introduced here
}
