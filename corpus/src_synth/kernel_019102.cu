// task: Shi-Tomasi Corner Detector score computation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   Ix: input image gradient in x direction, Iy: input image gradient in y direction, scores: output corner detector scores, w: width of the input image, h: height of the input image
// bounds: 0 <= x < w, 0 <= y < h
// launch: threads per block = (16, 16), blocks per grid = ((w + 15) / 16, (h + 15) / 16)
extern "C" __global__ void kernel_entry(const float* Ix, const float* Iy, float* scores, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y <= h) {  // Shift read index by +1
        float Ixx = Ix[y * w + x];
        float Ixy = Iy[y * w + x] * Ix[y * w + x];
        float Iyy = Iy[y * w + x];

        float det = Ixx * Iyy - Ixy * Ixy;
        float trace = Ixx + Iyy;

        scores[y * w + x] = det / (trace + 1e-6f);
    }
}
