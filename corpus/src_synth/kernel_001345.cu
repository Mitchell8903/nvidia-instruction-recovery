// task: Beam search probability update for a single time step (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   logits: input logits, next_probs: output probabilities, prev_scores: previous scores, beam_width: width of the beam
// bounds: gridDim.x = 1, blockDim.x = number_of_sequences, blockIdx.x = sequence_index, threadIdx.x = beam_index
// launch: kernel<<<1, number_of_sequences>>>(logits, next_probs, prev_scores, beam_width)

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* logits, float* next_probs, const float* prev_scores, int beam_width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= blockDim.x) return;

    next_probs[idx] = sigmoid(logits[idx]) * prev_scores[idx];
}
