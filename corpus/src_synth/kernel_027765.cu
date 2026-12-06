// task: Frame differencing and thresholding (uint8, output binary mask)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prev_frame: input previous frame, curr_frame: input current frame, out_mask: output binary mask
// bounds: prev_frame and curr_frame have dimensions width x height, out_mask has the same dimensions
// launch: grid stride loop with (width + blockDim.x - 1) / blockDim.x blocks and blockDim.x threads per block

extern "C" __global__ void kernel_entry(const unsigned char* prev_frame, const unsigned char* curr_frame, unsigned char* out_mask, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = idx % width;
    int y = idx / width;

    // Inject WAW data race by removing the conditional write
    out_mask[idx] = 255; // Both threads will write here, causing a race
}
