// task: Image warping using bilinear interpolation (half, single channel, I2(x+u, y+v))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_img (input image data), dest_img (output image data), u_map (U component of displacement map), v_map (V component of displacement map), width (width of the image), height (height of the image)
// bounds: src_img and dest_img are 2D arrays, u_map and v_map are 2D arrays with the same dimensions as src_img
// launch: gridDim.x * blockDim.x should be at least width, gridDim.y * blockDim.y should be at least height

extern "C" __global__ void kernel_entry(const float* src_img, float* dest_img, const float* u_map, const float* v_map, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float u = __ldg(&u_map[y * width + x]);
    float v = __ldg(&v_map[y * width + x]);

    int x1 = min(max(int(u), 0), width - 2);
    int y1 = min(max(int(v), 0), height - 2);

    float xu = u - x1;
    float yu = v - y1;

    float c00 = __ldg(&src_img[y1 * width + x1]);
    float c01 = __ldg(&src_img[y1 * width + x1 + 1]);
    float c10 = __ldg(&src_img[(y1 + 1) * width + x1]);
    float c11 = __ldg(&src_img[(y1 + 1) * width + x1 + 1]);

    // Inject WAW race by removing atomicity
    dest_img[y * width + x] = (1 - xu) * (1 - yu) * c00 + 
                             xu * (1 - yu) * c01 + 
                             (1 - xu) * yu * c10 + 
                             xu * yu * c11;
}
