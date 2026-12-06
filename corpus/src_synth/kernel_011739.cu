// task: Quadratic probing batched update (int keys, int new_vals) with thread-local updates and global merge
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys: input key array, new_vals: input value array, size: number of elements to process
// bounds: keys and new_vals must be at least 'size' elements long
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(int* keys, int* new_vals, int* output, int size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    int key = keys[tid];
    int newVal = new_vals[tid];

    // Quadratic probing
    int index = key % size;
    for (int i = 0; i < size; ++i) {
        if (output[index] == 0 || output[index] == key) {
            output[index] = newVal;
            break;
        }
        index = (index + i * i) % size;
    }
}
