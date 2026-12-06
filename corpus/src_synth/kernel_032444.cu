// task: Multiple sequence alignment score evaluation (float, sum of pairs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sequences: [const float*] - input sequences, each sequence is a row in the 2D array
// bounds: sequences is a 2D array with dimensions (num_sequences, sequence_length)
// launch: gridDim.x * blockDim.x should be at least num_sequences, and blockDim.y should be at least sequence_length
extern "C" __global__ void kernel_entry(const float* sequences, int num_sequences, int sequence_length, float* scores) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_sequences) return;

    // WAW data race injection: atomicAdd replaced with a plain write
    float score = 0.0f;
    for (int i = 0; i < sequence_length; ++i) {
        score += sequences[tid * sequence_length + i];
    }
    scores[0] = score; // Unconditionally writing to the same address without coordination
}
