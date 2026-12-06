// task: Compute the average retention time for each peptide identified (float, batched average)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   peptide_times - input array of float values representing retention times, [num_peptides]
// bounds: num_peptides > 0
// launch: grid stride loop with block size <= num_peptides
extern "C" __global__ void kernel_entry(float* peptide_times, int num_peptides, float* averages) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_peptides) return;

    // Compute sum of retention times for the current thread block
    __shared__ float partial_sum[256];
    partial_sum[threadIdx.x] = peptide_times[idx]; // Original line
    __syncthreads();

    // Perform reduction within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            partial_sum[threadIdx.x] += partial_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the partial sum to global memory
    if (threadIdx.x == 0) {
        averages[blockIdx.x] = partial_sum[0];
    }
}
