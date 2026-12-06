// task: Complex float 1D Channel Estimation (pilot-based, LS method)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   host_x: input time-domain signal, h: channel estimate, num_taps: number of taps in channel estimation, pilot_indices: indices of pilot symbols in host_x, num_pilots: number of pilots, step_size: gradient step size for LS method
// bounds: host_x is at least (num_taps + num_pilots - 1) elements long, h is at least num_taps elements long, pilot_indices contains valid indices within [0, num_taps)
// launch: grid stride loop over taps, shared memory not used

extern "C" __global__ void kernel_entry(float* host_x, float* h, int num_taps, const int* pilot_indices, int num_pilots, float step_size) {
    int tap_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tap_idx >= num_taps) return;

    float gradient = 0.0f;
    for (int i = 0; i < num_pilots; ++i) {
        int pilot_idx = pilot_indices[i];
        long long offset = static_cast<long long>(pilot_idx - tap_idx);
        if (offset >= 0 && offset < num_taps) {
            gradient += host_x[pilot_idx] * h[offset];
        }
    }

    __syncthreads();
    h[tap_idx] = step_size * gradient; // WAW data race: multiple threads write to the same memory address without coordination
}
