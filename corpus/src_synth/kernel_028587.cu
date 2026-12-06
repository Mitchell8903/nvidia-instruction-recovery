// task: Sparse embedding bag (sum) for float embeddings (sum looked-up vectors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   emb_vecs: input embeddings as a flat array [emb_dim x emb_size]
//         indices: input indices [bag_size]
//         offsets: offset for each bag in indices [bag_size + 1]
//         output: output sums [bag_size x emb_dim]
// bounds: emb_vecs is at least emb_dim * emb_size, indices and offsets are at least bag_size, output is at least bag_size * emb_dim
// launch: gridDim.x = (bag_size + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* emb_vecs, int* indices, int* offsets, float* output) {
    const int bag_id = blockIdx.x;
    const int emb_dim = blockDim.x;

    if (bag_id >= gridDim.x) {
        return;
    }

    int start_idx = offsets[bag_id];
    int end_idx = offsets[bag_id + 1];
    int bag_size = end_idx - start_idx;

    for (int i = threadIdx.x; i < emb_dim; ++i) {
        output[bag_id * emb_dim + i] = 0.0f;
    }

    __syncthreads();

    if (bag_size > 0) {
        int idx = indices[start_idx];
        for (int i = start_idx; i < end_idx; ++i) {
            int next_idx = indices[i];
            for (int j = threadIdx.x; j < emb_dim; ++j) {
                atomicAdd(output + bag_id * emb_dim + j, emb_vecs[next_idx * emb_dim + j]);
            }
        }
    }

    if (threadIdx.x == 0) { // Introduce barrier divergence
        __syncthreads();
    }
}
