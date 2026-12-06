// task: Compute a perspective projection of a box into an image (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points[3*n]: input 3D points; n: number of points; img_width: output image width; img_height: output image height; 
// bounds: points is not empty, n > 0, img_width > 0, img_height > 0
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* points, float* image, int n, int img_width, int img_height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = points[3 * idx];
        float y = points[3 * idx + 1];
        float z = points[3 * idx + 2];

        // Perspective projection
        float u = img_width * (x / (z + 1)) + 0.5f;
        float v = img_height * (y / (z + 1)) + 0.5f;

        // Bounds check for image coordinates
        if (u >= 0 && u < img_width && v >= 0 && v < img_height) {
            int idx2D = static_cast<int>(v * img_width + u);
            image[idx2D] = 1.0f; // Non-atomic write instead of atomicAdd
        }
    }
}
