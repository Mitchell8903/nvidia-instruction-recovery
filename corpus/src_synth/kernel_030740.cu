// task: Resampling audio signal with linear interpolation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_signal: float*, output_signal: float*, input_size: int, output_size: int
// bounds: input_size > 0, output_size > 0
// launch: gridDim.x * blockDim.x >= output_size

__device__ float linear_interpolate(float* signal, int index, float ratio) {
    int lower_index = static_cast<int>(index);
    float t = index - lower_index;
    return (1.0f - t) * signal[lower_index] + t * signal[lower_index + 1];
}

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, int input_size, int output_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    float ratio = static_cast<float>(idx) / (output_size - 1);
    int lower_index = static_cast<int>(ratio * (input_size - 1));
    if (lower_index >= input_size - 1) {
        lower_index = input_size - 2;
    }

    // Injected WAW race vulnerability
    output_signal[idx] = idx;  // Plain non-atomic write instead of atomic operation
}
