// task: Generate random crops from an image batch (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_data: input image data in float format (N x H x W)
//         N: number of images in the batch
//         H: height of each image
//         W: width of each image
//         crop_size: size of the crop (square)
//         out_data: output cropped data (N x crop_size x crop_size)
// bounds: N > 0, H >= crop_size, W >= crop_size
// launch: gridDim.x * blockDim.x = N, gridDim.y * blockDim.y = H - crop_size + 1, gridDim.z * blockDim.z = W - crop_size + 1

extern "C" __global__ void kernel_entry(float* img_data, int N, int H, int W, int crop_size, float* out_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const int y_start = blockIdx.y * blockDim.y + threadIdx.y;
    const int x_start = blockIdx.z * blockDim.z + threadIdx.z;

    if (y_start + crop_size > H || x_start + crop_size > W) return;

    float* out_img = out_data + idx * crop_size * crop_size;

    for (int y = 0; y < crop_size; ++y) {
        const int img_y = y_start + y;
        for (int x = 0; x < crop_size; ++x) {
            const int img_x = x_start + x;
            out_img[y * crop_size + x] = img_data[img_y * W + img_x];
        }
    }
}
