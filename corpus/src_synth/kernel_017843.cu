// task: Compute inverse perspective mapping from camera image for ground plane (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_image: input image pixels, out_map: output map pixels
// bounds: in_image dimensions are width x height, out_map dimensions are width x height
// launch: grid stride loop with bounds check

__device__ float inv_perspective(float x, float y, float cam_x, float cam_y, float k1, float k2, float p1, float p2) {
    float a = 1.0 + k1 * (x * x + y * y) + k2 * (x * x + y * y) * (x * x + y * y);
    float b = 2 * p1 * x + 2 * p2 * y;
    float c = cam_x - x + p1 * (x * x + y * y) + p2 * y * (x * x + y * y);
    float d = 2 * p1 * y + 2 * p2 * x;
    float e = cam_y - y + p1 * y * (x * x + y * y) + p2 * x * (x * x + y * y);

    float inv_a = a / (b * b + c * c);
    float inv_b = -b * inv_a;
    float inv_c = -c * inv_a;

    return inv_a * x + inv_b * y + inv_c;
}

extern "C" __global__ void kernel_entry(float* in_image, float* out_map, int width, int height, float cam_x, float cam_y, float k1, float k2, float p1, float p2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int i = idy * width + idx;
        out_map[i] = inv_perspective(idx, idy, cam_x, cam_y, k1, k2, p1, p2);
    }
}
