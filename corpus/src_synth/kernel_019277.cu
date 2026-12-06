// task: Left-Right consistency check and occlusion marking (int16 disparity maps)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const short* d_left,
    const short* d_right,
    short* d_disparity_map,
    unsigned int width,
    unsigned int height,
    short max_disparity)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    const int left_pixel = d_left[idy * width + idx];
    if (left_pixel == 0) {
        return; // Skip invalid pixels
    }

    for (short d = 0; d <= max_disparity; ++d) {
        const long long right_idx = idy * width + idx - d;
        // INTENTIONALLY REMOVED: if (right_idx < 0) { continue; } // Skip out-of-bounds indices
        const int right_pixel = d_right[idy * width + right_idx];
        if (left_pixel == right_pixel) {
            d_disparity_map[idy * width + idx] = d;
            break; // Found consistent disparity
        }
    }
}
