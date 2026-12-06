// task: Sparse embedding bag (max) for float embeddings (max looked-up vectors)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   embed_data: pointer to float embedding data
//         indices:  pointer to int index data
//         offsets:  pointer to int offset data
//         output:   pointer to float output buffer
// bounds: embed_data is n_embeddings x embed_dim, indices and offsets are in range [0, n_embeddings)
// launch: gridDim.x should be the number of bags, blockDim.x should be the maximum number of elements per bag

extern "C" __global__ void kernel_entry(const float* __restrict__ embed_data, const int* __restrict__ indices,
                                         const int* __restrict__ offsets, float* __restrict__ output) {
    int bag_id = blockIdx.x;
    int offset = offsets[bag_id];
    int next_offset = offsets[bag_id + 1]; // Change to next_offset - 1
    int num_elements = next_offset - offset;

    if (num_elements == 0) {
        output[bag_id] = 0.0f;
        return;
    }

    float max_value = embed_data[indices[offset]];
    for (int i = offset + 1; i < next_offset; ++i) { // Change to next_offset
        int index = indices[i];
        if (embed_data[index] > max_value) {
            max_value = embed_data[index];
        }
    }
    output[bag_id] = max_value;
}
