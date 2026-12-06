// task: Complex float 1D MVDR Beamforming (minimum variance distortionless response)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input signal, weights: beamforming weights, output: output signal, N: number of samples
// bounds: N > 0, data and weights are at least N elements long, output is at least N-1 elements long
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data, float* weights, float* output, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N - 1) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += data[i] * weights[i];
        }
        output[tid] = sum; // Removed __syncthreads() here
    }
}
