// task: Double hashing insert (int key, int val) to global memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   key (int): key to insert, val (int): value to associate with the key
// bounds: gridDim.x * blockDim.x must be greater than or equal to 1024 for safe operation
// launch: gridDim.x * blockDim.x should be a multiple of 32

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* flags, int key, int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) {
        if (keys[idx] == key) {
            vals[idx] = val;
            __syncthreads();
            return;
        }
    }
}
