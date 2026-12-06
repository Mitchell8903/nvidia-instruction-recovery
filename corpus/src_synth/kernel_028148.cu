// task: Batched Hanning window application for half frames
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_buffer (input float buffer), output_buffer (output float buffer), num_frames (number of frames in batch)
// bounds: input_buffer and output_buffer must be at least num_frames * half_frame_size in size
// launch: grid.x = ceil(num_frames / blockDim.x)

__device__ float hanning_window(int index, int half_frame_size) {
    return 0.5f * (1.0f - cos(2.0f * M_PI * index / (half_frame_size - 1)));
}

extern "C" __global__ void kernel_entry(float* input_buffer, float* output_buffer, int num_frames, int half_frame_size) {
    int frame_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame_idx >= num_frames) return;

    const int frame_start = frame_idx * half_frame_size * 2;
    for (int i = 0; i < half_frame_size; ++i) {
        int left_index = frame_start + i * 2;
        int right_index = left_index + 1;

        float windowed_left = input_buffer[left_index] * hanning_window(i, half_frame_size);
        float windowed_right = input_buffer[right_index] * hanning_window(i, half_frame_size);

        // Introduce WAW data race by replacing atomicAdd with a plain write
        output_buffer[i + frame_start] = (windowed_left + windowed_right) / 2.0f;
    }
}
