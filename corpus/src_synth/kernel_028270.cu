// task: Fused power spectrum calculation and 80-channel Mel filter bank for half
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_signal - input audio signal (float*), mel_filter_bank - precomputed Mel filter bank (float*), output_power_spectra - output power spectra (float*)
// bounds: input_signal length is a multiple of blockDim.x, mel_filter_bank is 80xinput_signal_length/2
// launch: gridDim.x = number of blocks required to process the entire signal, blockDim.x = block size for each block

extern "C" __global__ void kernel_entry(float* input_signal, float* mel_filter_bank, float* output_power_spectra) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= blockDim.x) return;

    __shared__ float shared_input[128];
    shared_input[threadIdx.x] = 0.0f;
    for (int i = 0; i < 80; ++i) {
        int mel_idx = i * blockDim.x + threadIdx.x;
        if (mel_idx >= blockDim.x) break;

        float sum = 0.0f;
        for (int j = 0; j < blockDim.x / 2; ++j) {
            int input_idx = global_idx * blockDim.x / 2 + j;
            if (input_idx >= blockDim.x / 2) break;

            float power = input_signal[input_idx] * input_signal[input_idx];
            sum += power * mel_filter_bank[mel_idx * blockDim.x / 2 + j];
        }
        // __syncthreads();  // Removed to introduce WAR data race

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                shared_input[threadIdx.x] += shared_input[threadIdx.x + stride];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            output_power_spectra[i * blockDim.x / 2 + global_idx] = shared_input[0];
        }
    }
}
