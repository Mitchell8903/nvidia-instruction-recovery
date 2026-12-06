// task: Calculate float individual contraction and oscillation factors for SMA
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input float array of size N, out_contraction: output float array of size N, out_oscillation: output float array of size N
// bounds: N > 0
// launch: grid-stride loop, block size can vary

__device__ void calculate_factors(float* in_data, float* out_contraction, float* out_oscillation, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float data = in_data[idx];
    out_contraction[idx] = data * 0.9f; // Example contraction factor
    out_oscillation[idx] = sin(data);     // Example oscillation factor

    if (threadIdx.x < 128) { __syncthreads(); } // Introducing barrier divergence
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_contraction, float* out_oscillation, long long N) {
    calculate_factors(in_data, out_contraction, out_oscillation, N);
}
