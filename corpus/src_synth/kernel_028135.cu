// task: Batched pre-emphasis with fused scaling for float frames
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   output_frames: float* - pointer to output audio frames
// bounds: output_frames is at least (batch_size * frame_length)
// launch: grid size: (batch_size + blockDim.x - 1) / blockDim.x, block size: any

extern "C" __global__ void kernel_entry(float* output_frames, const float* input_frames, const float pre_emphasis_alpha, int batch_size, int frame_length) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= static_cast<long long>(batch_size * frame_length)) return;

    int batch_id = global_index / frame_length;
    int frame_id = global_index % frame_length;

    // Ensure bounds for access to input_frames
    if (frame_id == 0) {
        output_frames[global_index] = pre_emphasis_alpha * input_frames[global_index];
    } else {
        output_frames[global_index - 1] = pre_emphasis_alpha * input_frames[global_index] + (1.0f - pre_emphasis_alpha) * input_frames[global_index - 1]; // Removed __syncthreads()
    }
}
