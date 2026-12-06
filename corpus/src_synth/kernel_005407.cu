// task: BLAKE3 hash, for a stream of chunks, generating intermediate hashes.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_in: input data buffer (const char*), n_chunks: number of chunks (int), chunk_size: size of each chunk (int), d_out: output hash buffer (char*)
// bounds: n_chunks > 0, chunk_size > 0, total input size <= INT_MAX
// launch: grid stride loop over chunks

__device__ void blake3_chunk_hash(const char* in, int offset, char* out) {
    // BLAKE3 implementation for a single chunk
    // (details omitted)
}

extern "C" __global__ void kernel_entry(const char* d_in, int n_chunks, int chunk_size, char* d_out) {
    int chunk_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk_id <= n_chunks) {  // Out-of-bounds READ: changed '<' to '<='
        blake3_chunk_hash(d_in, chunk_id * chunk_size, d_out + chunk_id * 32);
    }
}
