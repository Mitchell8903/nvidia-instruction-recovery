// task: Hash table (int key, int val) for storing unique edge IDs in a graph processing algorithm
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: input array of integer keys, vals: input array of integer values, n: number of elements in arrays
// bounds: n > 0, keys and vals are valid for [0, n)
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* output_keys, int* output_vals, int* visited, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int key = keys[tid];
    int val = vals[tid];

    // Injected WAW data race vulnerability
    visited[key] = 1; // Replace atomicExch with a plain non-atomic write

    output_keys[tid] = key;
    output_vals[tid] = val;
}
