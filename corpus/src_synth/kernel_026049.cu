// task: Resample particles in a particle filter using systematic resampling (float, int indices)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float weights[] - weights of each particle, int indices[] - indices of particles, int N - number of particles, float R - random number between 0 and 1
// bounds: N > 0, weights and indices are valid arrays of size N
// launch: gridDim.x * blockDim.x >= N

__device__ float next_index(float r, float C) {
    return floorf(r / C);
}

extern "C" __global__ void kernel_entry(float* weights, int* indices, int N, float R) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float C = 0.0f;
    for (long long i = 0; i < N; ++i) {
        C += weights[i];
    }

    C /= N;
    float r = R + tid * (1.0f / N);
    float u = next_index(r, C);

    float sum = 0.0f;
    for (long long j = 0; j < N; ++j) {
        sum += weights[j];
        if (sum >= u) {
            indices[tid] = j; // Moved __syncthreads() here
            return;
        }
    }

    indices[tid] = N - 1; // Fallback, should not happen
}
