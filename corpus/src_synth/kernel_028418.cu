// task: Compute pitch using AMDF for float audio frame
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, int frame_size, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_blocks = gridDim.x;

    if (tid >= frame_size / 2) return;

    const int step = blockDim.x * num_blocks;
    for (int s = step; s <= frame_size / 4; s += step) {
        float min_amdf = __FLT_MAX__;
        int min_index = 0;
        for (int i = tid; i < frame_size - s; i += blockDim.x * num_blocks) {
            float amdf = 0.0f;
            for (int j = 0; j < s; ++j) {
                amdf += fabs(input[i + j] - input[i + s + j]);
            }
            if (amdf < min_amdf) {
                min_amdf = amdf;
                min_index = i;
            }
        }
        __syncthreads();

        float avg_amdf = 0.0f;
        for (int i = tid; i < frame_size / 2; i += blockDim.x * num_blocks) {
            avg_amdf += min_amdf;
        }
        avg_amdf /= frame_size / 2;

        if (tid == 0) output[bid] = avg_amdf; // WAW race here
    }
}
