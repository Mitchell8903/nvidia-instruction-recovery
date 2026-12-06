// task: Zero-crossing rate calculation for `int16` audio frame
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   audio_frame: input audio frame as an int16 array, n_samples: number of samples in the frame
// bounds: 0 <= i < n_samples
// launch: (n_samples + block_size - 1) / block_size blocks per grid

__device__ bool zero_crossing(int16_t prev, int16_t curr) {
    return ((prev ^ curr) & 0x8000) != 0;
}

extern "C" __global__ void kernel_entry(const int16_t* audio_frame, int n_samples, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples - 1) return;

    int16_t prev = audio_frame[idx];
    int16_t curr = audio_frame[idx + 1];
    bool crossing = zero_crossing(prev, curr);

    // Write the result to shared memory first
    __shared__ float s_output[32];
    s_output[threadIdx.x] = crossing ? 1.0f : 0.0f;

    if (threadIdx.x == 0) {
        int start_idx = blockIdx.x * blockDim.x;
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += s_output[i];
        }
        output[blockIdx.x] = sum;
    }

    __syncthreads(); // Removed to create the WAR data race
}
