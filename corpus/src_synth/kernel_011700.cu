// task: Quadratic probing insert (int key, int val) to global memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - integer key to insert, val - integer value associated with the key
// bounds: key and val are within the range of int32_t
// launch: grid-stride loop, global memory access bounds checked

__device__ void quadratic_probing_insert(int* keys, int* vals, int key, int val, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long hash = idx;
    for (long long i = 0; i <= size; ++i) { // Change '<' to '<='
        if (keys[hash] == -1 || keys[hash] == key) {
            keys[hash] = key;
            vals[hash] = val;
            return;
        }
        hash = (idx + i * i) % size;
    }
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int key, int val, long long size) {
    if (threadIdx.x == 0) {
        quadratic_probing_insert(keys, vals, key, val, size);
    }
}
