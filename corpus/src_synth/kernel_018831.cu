// task: Compute optical flow magnitude for motion-based segmentation of `float` frames
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   prev_frame (input, float), curr_frame (input, float), flow_magnitude (output, float), width (int), height (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: width * height threads

__device__ float compute_flowMagnitude(float prev_x, float prev_y, float curr_x, float curr_y) {
    return sqrtf((curr_x - prev_x) * (curr_x - prev_x) + (curr_y - prev_y) * (curr_y - prev_y));
}

extern "C" __global__ void kernel_entry(const float* prev_frame, const float* curr_frame, float* flow_magnitude, int width, int height) {
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long x = blockIdx.x * blockDim.x + threadIdx.x;

    if (y < height && x < width) {
        float prev_x = prev_frame[(y * width) + x];
        float prev_y = prev_frame[(y * width) + x + width * height];
        float curr_x = curr_frame[(y * width) + x];
        float curr_y = curr_frame[(y * width) + x + width * height];

        if (x < width / 2) {
            __syncthreads();
        }

        flow_magnitude[(y * width) + x] = compute_flowMagnitude(prev_x, prev_y, curr_x, curr_y);
    }
}
