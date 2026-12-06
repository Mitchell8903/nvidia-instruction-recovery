// task: Signal-to-noise ratio calculation, float, per-region
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_snr(float signal, float noise) {
    if (noise == 0.0f) return 0.0f; // Avoid division by zero
    return 20.0f * log10(signal / noise);
}

extern "C" __global__ void kernel_entry(const float* input_signal, const float* noise_level, float* output_ratio, int signal_size) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.y * gridDim.z;
    if (idx >= signal_size) return;

    __shared__ float shared_signal[1];
    __shared__ float shared_noise[1];

    shared_signal[0] = input_signal[idx];
    shared_noise[0] = noise_level[idx];
    __syncthreads();

    output_ratio[idx + 1] = compute_snr(shared_signal[0], shared_noise[0]); // OOB write
}
