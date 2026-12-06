// task: Reverb decay calculation using statistical acoustics (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   h_out - output array to store the reverb decay values [out], n_samples - number of samples in the input and output arrays [in], h_input - input array containing the input signal [in]
// bounds: 0 <= h_out[i] for all i, 0 <= h_input[i] for all i, n_samples > 0
// launch: grid stride loop with block size of at least 1

__device__ float decay(float sample, float alpha) {
    return sample * alpha;
}

extern "C" __global__ void kernel_entry(float* h_out, const float* h_input, int n_samples, float alpha) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    h_out[i] = decay(h_input[i + 1], alpha); // Out-of-bounds read here
}
