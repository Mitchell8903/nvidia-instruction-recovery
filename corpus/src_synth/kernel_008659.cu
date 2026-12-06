// task: Batch image rotation (float, 90 degrees, multiple frames)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_image: input image data, out_image: output image data, width: image width, height: image height, num_frames: number of frames
// bounds: width and height must be positive integers, num_frames must be a non-negative integer
// launch: grid stride loop with bounds check

__device__ float4 rotate_point(float4 point, int width) {
    return make_float4(-point.y + width - 1.0f, point.x, 0.0f, point.w);
}

extern "C" __global__ void kernel_entry(const float* in_image, float* out_image, int width, int height, int num_frames) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    const long long linear_id = global_id / (width * height);

    if (linear_id >= num_frames) return;

    const int frame_offset = linear_id * width * height;
    const long long pixel_id = global_id % (width * height);
    const float4 point = make_float4(pixel_id % width, pixel_id / width, 0.0f, 1.0f);

    float4 rotated_point = rotate_point(point, width);
    int new_x = static_cast<int>(rotated_point.x + 0.5f);
    int new_y = static_cast<int>(rotated_point.y + 0.5f);

    if (new_x >= 0 && new_x < width && new_y >= 0 && new_y < height) {
        // Removed __syncthreads()
        out_image[frame_offset + new_y * width + new_x] = in_image[frame_offset + pixel_id];
    }
}
