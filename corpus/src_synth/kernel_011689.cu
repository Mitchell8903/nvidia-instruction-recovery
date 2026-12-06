// task: Linear probing lookup (int key) with key present probability hint
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys: input array of keys, n_keys: number of keys to process, probes: output array of probe counts, hit_prob: estimated hit probability for keys
// bounds: keys and probes are at least n_keys elements long
// launch: 1D block and grid

__device__ int linear_probe(int* keys, int key, int bucket_count) {
    for (int i = 0; i < bucket_count; ++i) {
        if (keys[i] == key) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* keys, int* probe_counts, int* hit_prob, int n_keys, int bucket_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_keys) return;

    int key = keys[tid];
    int prob = *hit_prob;  // assuming hit_prob is a pointer to a single float representing the probability
    int probe_count = linear_probe(keys, key, bucket_count);
    
    if (probe_count != -1) {
        __syncthreads();
        probe_counts[tid] = probe_count;
    }
}
