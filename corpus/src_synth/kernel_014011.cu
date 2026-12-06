// task: Float 1D Signal Energy computation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   signal - input float array of the signal
// bounds: signal size is a multiple of block size, grid size >= 1, block size >= 1
// launch: signal is padded to be a multiple of block size

extern "C" __global__ void kernel_entry(float* signal, int signal_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= signal_size) return;

    float energy = 0.0f;
    for (int i = tid; i < signal_size; i += blockDim.x * gridDim.x) {
        energy += signal[i] * signal[i];
    }

    __shared__ float shared_energy[256];
    int idx = threadIdx.x;
    shared_energy[idx] = energy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_energy[idx] += shared_energy[idx + s];
        }
        __syncthreads();
    }

    // Injected vulnerability: non-atomic write to the same address
    signal[blockIdx.x] = shared_energy[0];

    // Original line for reference:
    // if (idx == 0) {
    //     signal[blockIdx.x] = shared_energy[0];
    // }
}
