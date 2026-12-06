// task: Linear probing insert (char key, int val) for small char hashes
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* keys, int* vals, char key, int val, int capacity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    while (true) {
        if (keys[idx] == '\0') {
            keys[idx] = key;
            vals[idx] = val;
            __syncthreads();
            break;
        }
        if (keys[idx] == key) {
            vals[idx] = val;
            __syncthreads();
            break;
        }
        idx = (idx + 1) % capacity;
    }
}
