// task: Compute percentile of a large array of P&L values (float) using selection algorithm.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data  - input array of float P&L values
// bounds: in_data must be non-empty
// launch: grid size and block size can vary, but block size should be a power of 2
extern "C" __global__ void kernel_entry(float* out_percentile, const float* in_data, int n_values, float percentile) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    extern __shared__ float sdata[];

    // Load data into shared memory
    int index = bid * num_threads + tid;
    if (index < n_values) {
        sdata[tid] = in_data[index];
    } else {
        sdata[tid] = -1.0f; // Fill with a sentinel value for out-of-bounds indices
    }

    // Perform selection algorithm to find the k-th smallest element
    int stride = num_threads;
    while (stride > 1) {
        if (tid < stride / 2) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + stride / 2]);
        }
        stride /= 2;
    }

    // Move sync before write to introduce race
    __syncthreads();

    // Only the first thread in each block writes to global memory
    if (tid == 0) {
        out_percentile[bid] = sdata[0];
    }
}
