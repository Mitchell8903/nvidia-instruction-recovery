// task: Linear probing sum all values (int key, int val)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - unique integer keys, val - corresponding integer values
// bounds: key and val arrays have the same length
// launch: grid-stride loop with block size = 256

__device__ int hash(int key) {
    return abs(key) % 1024;
}

extern "C" __global__ void kernel_entry(int *key, int *val, int *output) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int n = gridDim.x * blockDim.x;

    for (int i = tid; i <= 1024; i += n) { // Change to i <= 1024
        __shared__ int shared_val[256];
        shared_val[threadIdx.x] = 0;
        __syncthreads();

        if (i < 1024) {
            int idx = hash(key[i]);
            atomicAdd(&output[idx], val[i]);
        }

        __syncthreads();
    }
}
