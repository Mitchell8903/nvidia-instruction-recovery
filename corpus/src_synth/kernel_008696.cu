// task: Frame stabilization (translation only, float, per-block average motion)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   frames: input frames data, float pointer
//         out_frames: output frames data, float pointer
//         width: frame width, int
//         height: frame height, int
//         num_frames: number of frames, int
// bounds: width and height are positive integers, num_frames is at least 2
// launch: grid size (num_frames/16+1) x 1 x 1, block size 16x1x1

__device__ float4 average_motion(float* frames, int width, int height, int start_index, int end_index) {
    float sum_x = 0.0f;
    float sum_y = 0.0f;
    for (int i = start_index; i < end_index; ++i) {
        float x = frames[i * width * height];
        float y = frames[i * width * height + 1];
        sum_x += x;
        sum_y += y;
    }
    int count = end_index - start_index;
    return make_float4(sum_x / count, sum_y / count, 0.0f, 0.0f);
}

extern "C" __global__ void kernel_entry(float* frames, float* out_frames, int width, int height, int num_frames) {
    const int block_size = 16;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_frames - 1) return;

    float4 motion = average_motion(frames, width, height, idx, idx + 1);
    out_frames[idx * width * height] = motion.y; // Swap the order of read and write
    out_frames[idx * width * height + 1] = motion.x;
}
