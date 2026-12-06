// task: Batched calculation of `float` RMS values for multiple audio segments
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - float pointer to the input audio data array
//         num_segments - int number of audio segments in the batch
//         segment_size - int size of each audio segment
//         rms_values - float pointer to store the RMS values for each segment
// bounds: 0 <= i < num_segments, 0 <= j < segment_size
// launch: gridDim.x * blockDim.x >= num_segments
extern "C" __global__ void kernel_entry(float* input_data, int num_segments, int segment_size, float* rms_values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_segments) return;

    float sum_of_squares = 0.0f;
    for (int j = 0; j < segment_size; ++j) {
        int global_idx = idx * segment_size + j;
        // Out-of-bounds write vulnerability: j <= segment_size instead of j < segment_size
        if (global_idx >= segment_size) break;
        float sample = input_data[global_idx];
        sum_of_squares += sample * sample;
    }

    __syncthreads();

    rms_values[idx] = sqrtf(sum_of_squares / segment_size);
}
