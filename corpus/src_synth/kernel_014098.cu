// task: Double 1D Polyphase Resampling using __ldg for filter taps
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data (input array of float), output_data (output array of float), filter_taps (filter taps array of float), num_samples (number of samples in input array), tap_count (number of filter taps)
// bounds: num_samples and tap_count are non-negative integers, input_data and output_data have at least num_samples elements each, filter_taps has at least tap_count elements
// launch: grid-stride loop with no shared memory

__device__ float ldg_float(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, const float* filter_taps, int num_samples, int tap_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        // Removed the if (threadIdx.x == 0) guard
        output_data[idx] = 0.0f;  // WAW race: multiple threads write to the same address without coordination
        for (int t = 0; t < tap_count; ++t) {
            int offset = idx - t;
            if (offset >= 0 && offset < num_samples) {
                output_data[idx] += ldg_float(&input_data[offset]) * ldg_float(&filter_taps[t]);
            }
        }
    }
}
