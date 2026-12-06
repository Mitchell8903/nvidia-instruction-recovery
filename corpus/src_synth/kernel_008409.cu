// task: Fisheye lens effect `float` out-of-place (bilinear)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height, focal_length: focal length, center_x: center of distortion, center_y: center of distortion
// bounds: width > 0, height > 0, focal_length > 0, center_x in [0, width), center_y in [0, height)
// launch: (width + blockDim.x - 1) / blockDim.x * ((height + blockDim.y - 1) / blockDim.y)

__device__ float bilinear_interpolate(float* img, int width, int height, float x, float y) {
    int x0 = floorf(x);
    int x1 = min(x0 + 1, width - 1);
    int y0 = floorf(y);
    int y1 = min(y0 + 1, height - 1);
    
    float s = x - x0;
    float t = y - y0;
    
    float q00 = img[y0 * width + x0];
    float q01 = img[y0 * width + x1];
    float q10 = img[y1 * width + x0];
    float q11 = img[y1 * width + x1];
    
    return (1 - s) * ((1 - t) * q00 + t * q10) + s * ((1 - t) * q01 + t * q11);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float focal_length, float center_x, float center_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx < width && idy < height) {
        float x = static_cast<float>(idx);
        float y = static_cast<float>(idy);
        
        // Apply fisheye distortion
        float dx = x - center_x;
        float dy = y - center_y;
        float r = sqrtf(dx * dx + dy * dy);
        if (r == 0.0f) {
            dst[idy * width + idx] = src[idy * width + idx];
        } else {
            float theta = atan2f(dy, dx);
            float r_new = focal_length * tan(r / focal_length);
            float x_new = center_x + r_new * cos(theta);
            float y_new = center_y + r_new * sin(theta);
            
            dst[idy * width + idx] = bilinear_interpolate(src, width, height, x_new, y_new); // Out-of-bounds write here
        }
    }
}
