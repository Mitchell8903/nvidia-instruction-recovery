// task: Batched feature vector concatenation for variable length utterances (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_vectors: input feature vectors, each of size 128, batch_size: number of sequences in the batch
// bounds: input_vectors is a pointer to an array of char pointers, batch_size <= gridDim.x * blockDim.x
// launch: one block per sequence in the batch

__device__ __forceinline__ void safe_concat(char* output, const char* input1, const char* input2) {
    for (int i = 0; i < 64; ++i) {
        output[i] = input1[i];
        output[64 + i] = input2[i];
    }
}

extern "C" __global__ void kernel_entry(const char** input_vectors, float* output_lengths, char* output_vectors, int batch_size) {
    const int seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_idx >= batch_size) return;

    const char* input_vector = input_vectors[seq_idx];
    char* output_vector = output_vectors + seq_idx * 128;

    if (threadIdx.x < 64) {
        __syncthreads();
    }
    safe_concat(output_vector, input_vector, input_vector + 64);
}
