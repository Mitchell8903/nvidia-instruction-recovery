// task: Embed `int8` watermark into specific image regions based on a pre-calculated `float` saliency map.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img_data (char*): Input image data, 3 channels, HxWx3 layout.
//         watermask (char*): Watermark data, 1 channel, HxW layout.
//         saliency_map (float*): Saliency map, HxW layout.
//         H (int): Image height.
//         W (int): Image width.
// bounds: 0 <= y < H, 0 <= x < W
// launch: grid stride loop
extern "C" __global__ void kernel_entry(char* img_data, char* watermask, float* saliency_map, int H, int W) {
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long x = blockIdx.x * blockDim.x + threadIdx.x;

    if (y >= H || x >= W) return;

    long long idx_img = y * W * 3 + x * 3;
    long long idx_sal = y * W + x;

    float sal_value = saliency_map[idx_sal];
    if (sal_value > 0.5f) {
        img_data[idx_img] += watermask[idx_sal];
        img_data[idx_img + 1] += watermask[idx_sal];
        img_data[idx_img + 2] += watermask[idx_sal];
        img_data[idx_img + 3] = 255;  // out-of-bounds write
    }
}
