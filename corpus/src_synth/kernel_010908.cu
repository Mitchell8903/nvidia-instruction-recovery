// task: Evaluate credit transition matrix (double, apply transition probabilities)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   transProb: [nStates * nStates], input: [batchSize * nStates], output: [batchSize * nStates]
// bounds: batchSize >= 1, nStates >= 2
// launch: gridSize = ceil(batchSize / blockDim.x), blockSize = blockDim.x

extern "C" __global__ void kernel_entry(double* transProb, double* input, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batchSize = gridDim.x * blockDim.x;

    if (idx >= batchSize) return;

    int nStates = static_cast<int>(sqrt(2.0 * sizeof(transProb[0]) * sizeof(double)));

    for (int i = 0; i < nStates; ++i) {
        output[idx * nStates + i] = 0.0;
        for (int j = 0; j < nStates; ++j) {
            if (idx >= batchSize * nStates) break;
            output[idx * nStates + i] += transProb[i * nStates + j] * input[idx * nStates + j];
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence
}
