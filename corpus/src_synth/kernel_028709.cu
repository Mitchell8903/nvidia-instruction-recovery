// task: Gather floats from multiple embedding vectors into a single vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   embed_vecs - input embedding vectors of size [num_vectors][vector_size]
//         out_vec    - output vector of size [vector_size]
// bounds: num_vectors > 0, vector_size > 0
// launch: grid-stride loop over vectors; block-size of 256 threads

__device__ void gather_vector(float* embed_vecs, float* out_vec, int vector_size, long long vector_index) {
    for (int i = threadIdx.x; i < vector_size; i += blockDim.x) {
        __syncthreads(); // Remove this barrier to introduce a RAW race
        out_vec[i] += embed_vecs[vector_index * vector_size + i];
    }
}

extern "C" __global__ void kernel_entry(float* embed_vecs, float* out_vec, int num_vectors, int vector_size) {
    long long vector_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector_index < num_vectors) {
        gather_vector(embed_vecs, out_vec, vector_size, vector_index);
    }
}
