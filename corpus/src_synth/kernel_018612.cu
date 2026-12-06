// task: Canny edge detector: Non-maximal suppression pass (angle-dependent)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   out: output image buffer, in: input image buffer, angles: angle map, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 31) / 32 * (height + 31) / 32

__device__ float get_value(const float* img, int width, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < width)
        return img[y * width + x];
    else
        return 0.0f;
}

extern "C" __global__ void kernel_entry(float* out, const float* in, const float* angles, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height)
        return;

    float value = in[idy * width + idx];
    float dir = angles[idy * width + idx];

    float x_dir = cos(dir);
    float y_dir = sin(dir);

    float diag1 = get_value(in, width, idx + (x_dir > 0 ? 1 : -1), idy + (y_dir > 0 ? 1 : -1));
    float diag2 = get_value(in, width, idx + (x_dir > 0 ? 1 : -1), idy + (y_dir < 0 ? 1 : -1));
    float horz1 = get_value(in, width, idx + (x_dir > 0 ? 1 : -1), idy);
    float horz2 = get_value(in, width, idx + (x_dir < 0 ? 1 : -1), idy);
    float vert1 = get_value(in, width, idx, idy + (y_dir > 0 ? 1 : -1));
    float vert2 = get_value(in, width, idx, idy + (y_dir < 0 ? 1 : -1));

    if ((value >= diag1 && value >= diag2) || 
        (value >= horz1 && value >= horz2) || 
        (value >= vert1 && value >= vert2)) {
        out[idy * width + idx] = value; // WAW race here
    } else {
        out[idy * width + idx] = 0.0f;
    }
}
