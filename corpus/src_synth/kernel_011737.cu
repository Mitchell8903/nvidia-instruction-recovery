// task: Quadratic probing insert (int key, int val) with pre-computed probe sequence
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* visited, char* mask, int capacity, const int key, const int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    long long hash = (long long)key * 123456789 + idx; // Example hash function
    for (int i = 0; i < capacity; ++i) {
        long long probe = (hash + i * i) % capacity;
        if (visited[probe] == 0) {
            __syncthreads();
            keys[probe] = key;
            vals[probe] = val;
            visited[probe] = 1;
            mask[probe] = 1;
            __syncthreads();
            break;
        }
    }
}
