// task: Blend multiple frames with weighted average (float, temporal)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   frames: pointer to array of float frames, weights: pointer to array of float weights, output: pointer to output frame
// bounds: frames and weights are at least num_frames elements long, output is a single frame
// launch: grid.x = 1, block.x = num_pixels

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(const float* frames, const float* weights, float* output, int num_frames, int num_pixels) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= num_pixels) return;

    float weighted_sum = 0.0f;
    for (int i = 0; i < num_frames; ++i) {
        const int frame_index = i * num_pixels + pixel;
        if (frame_index >= num_frames * num_pixels) break;
        // Remove the atomicAdd and replace with a non-atomic write
        weighted_sum += frames[frame_index] * weights[i];
    }

    // Remove the if (threadIdx.x == 0) guard that serialises writes from multiple threads to one slot
    output[pixel] = clamp(weighted_sum, 0.0f, 255.0f);
}
