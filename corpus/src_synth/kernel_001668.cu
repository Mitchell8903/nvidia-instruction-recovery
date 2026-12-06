// task: Calculate token embeddings (lookup + positional encoding + dropout) for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   token_ids (input), embeddings (input), positional_encodings (input), output (output), dropout_mask (input)
// bounds: token_ids, embeddings, positional_encodings have the same dimensions
// launch: grid size should match number of tokens, block size should fit in shared memory

__device__ float dropout(float value, int mask) {
    return (mask == 0) ? value : 0.0f;
}

extern "C" __global__ void kernel_entry(int* token_ids, const float* embeddings, const float* positional_encodings, float* output, const int* dropout_mask) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < gridDim.x) {
        const int token_id = token_ids[tid];
        const float* embed_row = embeddings + token_id * 512; // Assuming fixed embedding dimension of 512
        const float* pos_enc_row = positional_encodings + tid * 512;
        float* out_row = output + tid * 512;

        for (int i = 0; i <= 512; ++i) { // Change from < to <=
            out_row[i] = embed_row[i] + pos_enc_row[i];
            out_row[i] = dropout(out_row[i], dropout_mask[tid]);
        }
    }
}
