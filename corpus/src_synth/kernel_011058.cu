// task: Project and de-duplicate int32 column using warp-level primitives.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data (input array), dst_data (output array), n_elements (number of elements)
// bounds: src_data must be aligned to 32 bytes, n_elements must be positive
// launch: min grid size = 1, max grid size = 65535; block size = warp size (32 threads)

extern "C" __global__ void kernel_entry(int* src_data, int* dst_data, int n_elements) {
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= static_cast<unsigned int>(n_elements)) return;

    // Load data into shared memory
    __shared__ int shared_data[32];
    shared_data[tid] = src_data[bid];

    // Deduplicate using warp-level primitives
    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (tid >= offset) {
            shared_data[tid] -= shared_data[tid - offset];
        }
    }

    // Write result to output array
    __syncthreads(); // Remove the sync here
    if (tid == 0) {
        dst_data[bid] = shared_data[31];
    }
}
