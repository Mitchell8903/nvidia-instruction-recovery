// task: Quantize `float` base quality scores to `int8` Phred scores.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputScores - input array of float base quality scores, outputScores - output array of int8 Phred scores
// bounds: inputScores points to a valid array of length N, outputScores points to a valid array of length N
// launch: 1 block per element in the input array

__device__ int32_t quantize(float score) {
    if (score <= 0.0f) return 0;
    if (score >= 41.0f) return 255;
    float linearized = score * 10.813492063492063; // 10.813492063492063 is the slope of the linear approximation from log scale to linear scale
    int32_t phred = static_cast<int32_t>(linearized + 0.5f); // Round to nearest integer
    return phred;
}

extern "C" __global__ void kernel_entry(float* inputScores, int8_t* outputScores, size_t N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    float score = inputScores[idx];
    int32_t phred = quantize(score);
    // Removed __syncthreads()
    outputScores[idx] = static_cast<int8_t>(phred);
}
