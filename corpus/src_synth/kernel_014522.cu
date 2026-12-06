// task: 1D forward DWT for multi-channel audio data (float, Haar)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data: input multi-channel audio data in float format
// bounds: src_data is of size N * channels where N is a power of 2
// launch: grid_size = ceil(N / (2 * blockDim.x)), block_size > 0

extern "C" __global__ void kernel_entry(float* src_data, int N, int channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * channels) return;

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = src_data[idx];
    // Removed syncthreads here
    for (int s = 1; s < N; s <<= 1) {
        const int j = idx / (N / s);
        if ((j & s) == 0) {
            const int even_idx = idx;
            const int odd_idx = even_idx + (N / (2 * s));
            shared_data[threadIdx.x] = 0.5f * (shared_data[even_idx] + shared_data[odd_idx]);
        }
        __syncthreads();
    }

    src_data[idx] = shared_data[threadIdx.x];
}
