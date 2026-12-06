// task: Hash table (int key, int val) for mapping integer IDs to string pointers (values are pointers)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int key = keys[idx];
    for (int i = 0; i < size; ++i) {
        if (keys[i] == key) {
            output[idx] = vals[i];
            __syncthreads();
            return;
        }
    }

    output[idx] = -1; // Key not found
    __syncthreads();
}
