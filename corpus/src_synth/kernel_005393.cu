// task: BLAKE3 chunk chaining function for two child hashes per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_child_hashes_out: output buffer for the chained hashes, float[8]
// bounds: grid size must be at least 1; block size can vary but should be small enough to fit shared memory constraints
// launch: requires exactly one thread per hash chunk

__device__ void blake3_chunk_chaining(float* d_child_hashes, float* d_parent_hash) {
    // Shared memory to store intermediate results
    __shared__ float s_intermediate[8];

    int idx = threadIdx.x;
    if (idx < 8) {
        s_intermediate[idx] = d_child_hashes[idx];
    }

    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (idx < i) {
            s_intermediate[idx] += s_intermediate[idx + i];
        }
    }

    // Race condition: read before write
    float sum = s_intermediate[0];

    // Write the result to global memory
    if (idx == 0) {
        d_child_hashes[0] = sum;
    }
}

extern "C" __global__ void kernel_entry(float* d_child_hashes_in, float* d_child_hashes_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x) {
        blake3_chunk_chaining(d_child_hashes_in + idx * 8, d_child_hashes_out + idx * 8);
    }
}
