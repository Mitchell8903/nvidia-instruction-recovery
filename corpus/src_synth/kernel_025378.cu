// task: Calculate leaf values for a classification tree (majority vote, int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array [int], 
//         num_samples: number of samples in the dataset [int],
//         sample_indices: pointer to array of indices for the samples [int],
//         leaf_counts: pointer to shared memory for storing counts [int],
// bounds: num_samples <= blockDim.x
// launch: 1 thread per sample

extern "C" __global__ void kernel_entry(int* input_data, int num_samples, int* sample_indices, int* leaf_counts) {
    // Calculate global index
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx >= num_samples) return;

    // Get the current sample's index and value
    int sample_idx = sample_indices[global_idx];
    int sample_value = input_data[sample_idx];

    // Calculate leaf index using a simple hash function
    int leaf_idx = __umul24(sample_value, 17);
    leaf_idx = (leaf_idx < num_samples) ? leaf_idx : num_samples - 1;

    // Atomic increment for majority vote
    atomicAdd(&leaf_counts[leaf_idx], 1);

    // Out-of-bounds write vulnerability
    int* out = &leaf_counts[num_samples];
    *out = 0; // This line introduces an out-of-bounds write
}
