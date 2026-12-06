// task: Linear probing find maximum value (int key, int val)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* max_val) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    __shared__ int shared_max[256];
    if (tid < 256) {
        shared_max[tid] = -1;
    }
    __syncthreads();

    for (long long i = tid; i < n; i += n) {
        if (keys[i] != -1 && vals[i] > shared_max[0]) {
            shared_max[0] = vals[i];
        }
    }

    for (int s = 128; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            if (shared_max[tid + s] > shared_max[tid]) {
                shared_max[tid] = shared_max[tid + s];
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        atomicMax(max_val, shared_max[0]);
    }
}
