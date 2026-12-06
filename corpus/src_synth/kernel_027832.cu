// task: Copy `double` audio samples from input to output buffer
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_in - input audio samples, d_out - output audio samples, n_samples - number of samples
// bounds: none, assumes valid pointers and non-negative n_samples
// launch: grid stride loop over n_samples

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_samples) {
        d_out[idx] = d_in[idx]; // Race condition: write before read
        __syncthreads();       // Missing barrier
    }
}
