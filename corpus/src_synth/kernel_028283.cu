// task: Fused 40-channel Mel filter bank and log compression for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data array of size N, weights: filter weights matrix of size MxN, output: output data array of size M
// bounds: N >= 1, M >= 1
// launch: grid stride loop, block size 256
extern "C" __global__ void kernel_entry(float* input, float* weights, float* output) {
    const int M = blockDim.y * gridDim.y;
    const int N = blockDim.x * gridDim.x;

    const int idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < M && idy < N) {
        float sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            sum += weights[idx * N + j] * input[idy];
        }
        output[idx * N + idy] = sum; // Non-atomic write instead of atomicAdd
    }
}
