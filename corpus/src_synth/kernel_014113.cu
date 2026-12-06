// task: Float 1D Band-stop filter (Butterworth design)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input signal array, output: filtered output signal array, 
//         length: number of elements in the input and output arrays,
//         cutoff_freq: cutoff frequency of the filter (0.0 to 0.5),
//         num_taps: number of taps in the filter
// bounds: length > 0, 0 < cutoff_freq < 0.5, 1 <= num_taps <= 32
// launch: 1 block with grid stride loop

__device__ float butterworth_filter(float *input, int idx, int length, float cutoff_freq, int num_taps) {
    int half_taps = num_taps / 2;
    float filter_output = 0.0f;
    
    for (int i = -half_taps; i <= half_taps; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < length) {
            filter_output += input[neighbor_idx];
        }
    }
    
    return filter_output * cutoff_freq * cutoff_freq;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int length, float cutoff_freq, int num_taps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < length) {
        output[idx] = butterworth_filter(input, idx, length, cutoff_freq, num_taps);
        __syncthreads();  // Remove this to introduce WAR data race
    }
}
