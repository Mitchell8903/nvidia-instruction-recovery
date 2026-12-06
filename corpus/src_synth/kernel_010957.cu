// task: Calculate expected loss for loan portfolio (float, credit score based, vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* scores - Array of credit scores, size N
// bounds: N >= 1
// launch: grid-stride loop with one thread per element

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(float* scores, float* expected_loss, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    float score = scores[idx]; // Read
    __syncthreads();           // Missing barrier
    float pred = sigmoid(score);
    expected_loss[idx] = log(pred); // Write
}
