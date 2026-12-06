// task: Quadratic probing batched lookup (int keys) with shared memory cache
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys - input array of int keys to look up, values - output array for corresponding values, table - hash table, size - size of hash table, stride - batch stride
// bounds: keys and values are within grid dimensions; table is valid; size is power of two; stride > 0
// launch: 1D grid with multiple blocks

extern "C" __global__ void kernel_entry(int* keys, float* values, const float* table, int size, int stride) {
    __shared__ float shared_table[512];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < stride) {
        int key = keys[index];
        int hash_index = key & (size - 1);
        int probe = 0;

        while (true) {
            int cache_index = hash_index + probe * probe;
            if (cache_index >= size) {
                cache_index -= size;
            }

            shared_table[threadIdx.x] = table[cache_index];
            __syncthreads();

            if (shared_table[threadIdx.x] != 0.0f && key == hash_index) {
                values[index] = shared_table[threadIdx.x];
                break;
            } else if (shared_table[threadIdx.x] == 0.0f) {
                values[index] = 0.0f;
                break;
            }

            probe++;
        }
    }
}
