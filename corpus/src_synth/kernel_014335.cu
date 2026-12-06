// task: Wavelet Packet Transform (WPT) for single node decomposition (Haar, 1D, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in (input signal), out (output wavelet packet transform), n (length of input)
// bounds: n is a power of 2
// launch: grid size = (n/2)/block_size, block size = 16
extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    const int a_idx = idx;
    const int d_idx = n / 2 + idx;

    const float a_val = in[a_idx];
    // Removed __syncthreads()
    const float d_val = in[d_idx];

    const float a_out = (a_val + d_val) * 0.5f;
    const float d_out = (a_val - d_val) * 0.5f;

    out[2 * idx] = a_out;
    out[2 * idx + 1] = d_out;
}
