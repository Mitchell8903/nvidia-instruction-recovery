// task: Hash table (int key, int val) for a reduction operation over values, grouped by key
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys: input array of integers representing keys
//         vals: input array of integers representing values to be reduced
// bounds: keys and vals must have the same length
// launch: grid size is equal to the number of unique keys, block size is 1

extern "C" __global__ void kernel_entry(int* keys, int* vals) {
    int tid = threadIdx.x;
    int key = keys[tid];
    
    // Find the starting index for the current key
    int start_idx = -1;
    for (int i = 0; i < tid && keys[i] != key; ++i) {
        if (keys[i] == key) {
            start_idx = i;
        }
    }
    
    // Check if we found a valid starting index
    if (start_idx == -1) {
        return; // This thread does not need to reduce anything
    }
    
    int val = vals[tid];
    for (int i = start_idx + 1; keys[i] == key; ++i) {
        val += vals[i];
    }
    
    // Write the reduced value back to global memory
    vals[start_idx + 1] = val; // Out-of-bounds write vulnerability
}
