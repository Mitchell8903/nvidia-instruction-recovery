// task: Simulate transcoding attack (MPEG compression) on `float` watermarked video.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_data: input float video frame data, dst_data: output float video frame data, watermark: float watermark value, width: int image width, height: int image height
// bounds: src_data and dst_data must be valid pointers to device memory of size width * height * sizeof(float). watermark should be in [0.0, 1.0]. width and height must be positive integers.
// launch: gridDim.x * blockDim.x >= height, gridDim.y * blockDim.y >= width

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, float watermark, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        // Injected WAW data race
        dst_data[idx] = src_data[idx] * watermark;  // Removed atomic operation and conditional guard
    }
}
