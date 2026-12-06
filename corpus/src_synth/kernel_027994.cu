// task: Speaker protection limiter (float, fast attack, slow release, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input:  input signal [input_size], output: output signal [input_size],
//         threshold: threshold level [1], attack: attack time constant [1],
//         release: release time constant [1]
// bounds: input_size > 0, threshold > 0, attack > 0, release > 0
// launch: threads_per_block = min(256, input_size), blocks_per_grid = (input_size + 255) / 256

__device__ float limiter(float sample, float threshold, float attack, float release, float* history, bool is_attack) {
    if (is_attack) {
        if (sample > history[0]) {
            history[0] += (sample - history[0]) * attack;
        } else {
            history[0] = sample;
        }
    } else {
        if (sample < history[0]) {
            history[0] -= (history[0] - sample) * release;
        } else {
            history[0] = sample;
        }
    }
    return history[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, float threshold, float attack, float release, float* history) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sample = input[idx];
    bool is_attack = sample > threshold;
    __syncthreads(); // Remove this barrier
    output[idx] = limiter(sample, threshold, attack, release, history + idx * 2, is_attack);
}
