// task: Compute SIFT keypoint descriptor (float32, 128-dim, without L2 normalization)
// injection_type: safe

#include <cuda_runtime.h>

// args:   im_data: input image data (float), w: width, h: height, x: keypoint x, y: keypoint y, scale: scale factor, orient: orientation in radians
// bounds: 0 <= x < w, 0 <= y < h, 0.5 <= scale <= 4.0, -PI <= orient <= PI
// launch: grid stride loop over keypoints

extern "C" __global__ void kernel_entry(float* im_data, float* descriptors, int w, int h, float x, float y, float scale, float orient) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128) return;

    float dx = idx % 16 - 7.5f;
    float dy = idx / 16 - 7.5f;
    float angle = orient + atan2(dy, dx);
    float r = sqrt(dx * dx + dy * dy);

    if (r == 0) return;

    int x_int = static_cast<int>(x + scale * dx + 0.5f);
    int y_int = static_cast<int>(y + scale * dy + 0.5f);

    if (x_int < 1 || x_int >= w - 2 || y_int < 1 || y_int >= h - 2) return;

    float descriptor[16];
    for (int i = 0; i < 16; ++i) {
        int x_off = i % 4;
        int y_off = i / 4;
        float weight = exp(-(x_off * x_off + y_off * y_off) / 2.0f);
        descriptor[i] = 0;

        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int nx_int = x_int + kx;
                int ny_int = y_int + ky;
                float norm_factor = exp(-(nx_int * nx_int + ny_int * ny_int) / 2.0f);
                descriptor[i] += weight * norm_factor * im_data[ny_int * w + nx_int];
            }
        }
    }

    descriptors[idx] = descriptor[idx % 16];
}
