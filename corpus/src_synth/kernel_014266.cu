// task: 2D inverse Haar DWT for HH reconstruction (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input array of size N*N
// bounds: N must be a power of 2
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* output) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N * N) return;

    float val = output[idx];
    float a = 0.5f * (val + 1.0f);
    float b = 0.5f * (val - 1.0f);

    int i = idx / N;
    int j = idx % N;

    if (i % 2 == 0) {
        output[idx] = a; // Removed __syncthreads() here
        output[i * N + (j ^ 1)] = b;
    } else {
        output[idx] = b;
        output[i * N + (j ^ 1)] = a;
    }
}
