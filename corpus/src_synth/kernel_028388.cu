// task: Compute Delta-Delta coefficients for variable length half MFCC vectors
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input MFCC vectors, each of variable length
// bounds: input[i] is valid for i in [0, len[i)-1], where len[i] is the length of vector i
// launch: N threads per block, at least 2 blocks per stream

extern "C" __global__ void kernel_entry(float* input, int* lengths, float* output, int num_vectors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors) return;

    int len = lengths[idx];
    if (len < 3) {
        output[idx] = 0.0f; // Not enough data for Delta-Delta
        return;
    }

    float prev_prev = input[idx * len + 0];
    float prev = input[idx * len + 1];
    float curr;

    __syncthreads(); // Remove this barrier

    output[idx * (len - 2)] = 0.0f; // First value is zero

    for (int i = 2; i < len - 1; ++i) {
        curr = input[idx * len + i];
        output[idx * (len - 2) + (i - 1)] = prev - prev_prev;
        prev_prev = prev;
        prev = curr;
    }

    output[idx * (len - 2) + (len - 2)] = 0.0f; // Last value is zero
}
