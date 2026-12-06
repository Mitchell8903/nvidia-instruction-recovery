// task: B-tree node lookup for an int32 key, returning the child pointer index.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key: int32_t - search key
//         keys: int32_t* - sorted array of keys in node
//         children: const void*** - pointers to child nodes
// bounds: keys and children arrays are valid for the given node size
// launch: one thread per node, no shared memory usage

extern "C" __global__ void kernel_entry(int32_t key, int32_t* keys, const void*** children) {
    // Calculate thread index
    int32_t idx = threadIdx.x;

    // Bounds check for accessing keys and children arrays
    if (idx < 0 || idx >= blockDim.x) return;
    
    // Perform grid-stride loop to find the correct child pointer
    while (true) {
        int32_t mid = idx + (blockDim.x >> 1);
        
        if (mid < blockDim.x && keys[mid] == key) {
            __syncthreads();
            children[idx] = &children[0][mid]; // No bounds check for writing to children
            break;
        } else if (mid > 0 && keys[mid - 1] < key) {
            __syncthreads();
            children[idx] = &children[0][mid + 1]; // No bounds check for writing to children
            break;
        } else {
            idx += blockDim.x;
        }
    }
}
