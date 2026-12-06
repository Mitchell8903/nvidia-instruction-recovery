// task: Detect Shi-Tomasi corners (float32, min(lambda1, lambda2) criteria)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   corners: output array of detected corner indices, img: input image data, width: image width, height: image height, lambda1: first eigenvalue, lambda2: second eigenvalue
// bounds: 0 <= x, y < width, height; 0 <= corners[i] < width * height
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* corners, const float* img, int width, int height, float lambda1, float lambda2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    // Compute the gradient at (x, y)
    float gx = img[(y+1)*width + x] - img[(y-1)*width + x];
    float gy = img[y*width + (x+1)] - img[y*width + (x-1)];

    // Compute the second derivatives
    float gxx = img[(y+1)*width + x] + img[(y-1)*width + x] - 2 * img[idx];
    float gyy = img[y*width + (x+1)] + img[y*width + (x-1)] - 2 * img[idx];
    float gxy = 0.5f * (img[(y+1)*width + (x+1)] - img[(y+1)*width + (x-1)] - img[(y-1)*width + (x+1)] + img[(y-1)*width + (x-1)]);

    // Compute the eigenvalues
    float trace = gxx + gyy;
    float determinant = gxx * gyy - gxy * gxy;
    float lambda[2];
    lambda[0] = 0.5f * (trace + sqrt(trace * trace - 4 * determinant));
    lambda[1] = 0.5f * (trace - sqrt(trace * trace - 4 * determinant));

    // Sort eigenvalues
    if (lambda[0] < lambda[1]) {
        float temp = lambda[0];
        lambda[0] = lambda[1];
        lambda[1] = temp;
    }

    // Apply Shi-Tomasi criteria
    if (min(lambda[0], lambda[1]) > lambda1) {
        corners[idx] = 1.0f;
    } else {
        corners[idx] = 0.0f;
    }
}
