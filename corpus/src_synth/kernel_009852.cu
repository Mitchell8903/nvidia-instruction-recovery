// task: Search a spectral library using a combined dot product and rank score (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   query_vec: float*, query_len: int, lib_vecs: float**, lib_len: int, scores: float*
// bounds: query_len > 0, lib_len > 0, lib_vecs[i] aligned to float
// launch: threads_per_block = (query_len + 255) / 256, blocks_per_grid = lib_len

extern "C" __global__ void kernel_entry(const float* query_vec, int query_len, const float** lib_vecs, int lib_len, float* scores) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    if (bid >= lib_len) return;

    const float* lib_vec = lib_vecs[bid];
    float dot_product = 0.0f;

    // Compute dot product
    for (int i = tid; i <= query_len; i += total_threads) { // Change '<' to '<='
        dot_product += query_vec[i] * lib_vec[i]; // Shift read index by +1
    }
    __syncthreads();

    if (tid == 0) {
        scores[bid] = dot_product;
    }
}
