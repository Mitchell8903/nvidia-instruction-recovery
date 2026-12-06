// task: Sort `int` array where keys are non-uniform integers (adaptive Radix sort)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int getDigit(int key, int digit) {
    return (key / static_cast<int>(pow(10, digit))) % 10;
}

extern "C" __global__ void kernel_entry(int* keys, int n, int digits) {
    extern __shared__ int shared_keys[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        shared_keys[tid] = keys[gid];
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    for (int digit = 0; digit < digits; ++digit) {
        int* bucket[10] = {nullptr};
        int count[10] = {0};

        if (gid < n) {
            int key = shared_keys[tid];
            int d = getDigit(key, digit);
            bucket[d] = &shared_keys[gid + tid * 10];
            count[d]++;
        }

        __syncthreads();

        for (int i = 1; i < 10; ++i) {
            count[i] += count[i - 1];
        }

        for (int i = n - 1; i >= 0; --i) {
            int key = shared_keys[i];
            int d = getDigit(key, digit);
            bucket[d][--count[d]] = key;
        }

        __syncthreads();
    }

    if (gid < n) {
        keys[gid] = shared_keys[tid];
    }
}
