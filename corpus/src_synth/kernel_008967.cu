// task: Batched pairwise alignment of protein sequences (float, BLOSUM, small batches)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ seq1, // input sequence 1 data
    const float* __restrict__ seq2, // input sequence 2 data
    float* __restrict__ output,     // output matrix for alignment scores
    int n1,                         // length of sequence 1
    int n2,                         // length of sequence 2
    int batch_size                  // batch size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < n2; ++j) {
            // Calculate alignment score using BLOSUM matrix
            float score = seq1[idx * n1 + i] * seq2[idx * n2 + j];
            if (threadIdx.x % 2 == 0) {
                __syncthreads();
            }
            atomicAdd(&output[idx * n1 * n2 + i * n2 + j], score);
        }
    }
}
