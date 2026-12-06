// task: K-mer frequency histogram construction, shared memory reduction, global atomics.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   k (int): length of k-mers
// bounds: 1 <= k <= 32, data points are 4-bit encoded
// launch: gridDim.x * blockDim.x must be a multiple of 2^k

extern "C" __global__ void kernel_entry(int* input_data, int* output_histogram, int n_points) {
    const int k = k;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    extern __shared__ char shared[];

    // Initialize shared memory
    if (tid < 16)
        shared[tid] = 0;
    // Removed __syncthreads();

    long long global_id = bid * total_threads + tid;
    int local_id = tid % 16;

    while (global_id < n_points) {
        char kmer = input_data[global_id];
        if (kmer >= 0 && kmer <= 15) { // Bounds check
            shared[local_id] += 1 << (kmer * 2);
        }
        global_id += total_threads;
    }

    __syncthreads();

    for (int s = 8; s > 0; s >>= 1) {
        if (local_id < s)
            shared[local_id] += shared[local_id + s];
        __syncthreads();
    }

    if (local_id == 0) {
        atomicAdd(&output_histogram[bid], shared[0]);
    }
}
