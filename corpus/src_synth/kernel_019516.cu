// task: Resize image (bilinear interpolation, float, 2x downsample).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data, dst_image: output image data, width: input image width, height: input image height, new_width: output image width, new_height: output image height
// bounds: width > 0, height > 0, new_width > 0, new_height > 0, src_image is at least width*height*sizeof(float) bytes, dst_image is at least new_width*new_height*sizeof(float) bytes
// launch: gridDim.x * blockDim.x >= new_width, gridDim.y * blockDim.y >= new_height

__device__ float bilinear_interpolate(const float* image, int width, int x, float y) {
    if (x < 0 || x >= width - 1 || y < 0 || y >= width - 1) return 0.0f;
    
    int x1 = static_cast<int>(x);
    int y1 = static_cast<int>(y);
    float dx = x - x1;
    float dy = y - y1;
    
    float value = 
        (1.0f - dx) * (1.0f - dy) * image[y1 * width + x1] +
        dx * (1.0f - dy) * image[y1 * width + x1 + 1] +
        (1.0f - dx) * dy * image[(y1 + 1) * width + x1] +
        dx * dy * image[(y1 + 1) * width + x1 + 1];
    
    return value;
}

extern "C" __global__ void kernel_entry(const float* src_image, float* dst_image, int width, int height, int new_width, int new_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < new_width && y < new_height) {
        float src_x = static_cast<float>(x) * (width - 1.0f) / (new_width - 1.0f);
        float src_y = static_cast<float>(y) * (height - 1.0f) / (new_height - 1.0f);
        
        dst_image[y * new_width + x] = bilinear_interpolate(src_image, width, src_x, src_y);
    }
}
