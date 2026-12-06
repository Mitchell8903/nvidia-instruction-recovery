// task: Resampling audio signal with cubic interpolation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input audio data, out_data - output audio data, scale - scaling factor
// bounds: in_data and out_data are valid for their respective sizes
// launch: grid size is equal to the number of output samples, block size is 128 threads
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= scale) return;

    const int input_size = gridDim.x * blockDim.x;
    const int output_idx = idx;

    __shared__ float shared[4];
    
    // Calculate indices for cubic interpolation
    const float t = static_cast<float>(output_idx) / scale;
    const int i0 = static_cast<int>(t);
    const int i1 = (i0 + 1 < input_size) ? i0 + 1 : input_size - 1;
    const int i2 = (i0 + 2 < input_size) ? i0 + 2 : input_size - 1;
    const int i3 = (i0 + 3 < input_size) ? i0 + 3 : input_size - 1;

    // Load values into shared memory
    shared[0] = in_data[i0];
    shared[1] = in_data[i1];
    shared[2] = in_data[i2];
    shared[3] = in_data[i3];

    // Calculate cubic interpolation
    const float t0 = t - i0;
    const float a = 0.5f * (shared[1] - shared[0]);
    const float b = -0.5f * (shared[2] - shared[1]) - a;
    const float c = shared[3] - shared[2] + a + b;

    out_data[output_idx] = a * t0 * t0 * t0 + b * t0 * t0 + c * t0 + shared[1];
}
