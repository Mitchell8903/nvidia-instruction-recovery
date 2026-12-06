// task: Float 2D Canny edge detection (hysteresis thresholding step)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image, out: output image, loThresh: lower threshold, hiThresh: higher threshold, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 15) / 16 * (height + 31) / 32

extern "C" __global__ void kernel_entry(float* in, float* out, float loThresh, float hiThresh, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float currentValue = in[y * width + x];
        if (currentValue > hiThresh) {
            out[y * width + x] = 1.0f;
        } else if (currentValue >= loThresh) {
            bool isEdge = false;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int nx = x + j;
                    int ny = y + i;
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        float neighborValue = in[ny * width + nx];
                        if (neighborValue > hiThresh) {
                            isEdge = true;
                            break;
                        }
                    }
                }
                if (isEdge) break;
            }
            out[y * width + x] = isEdge ? 0.5f : currentValue;
        } else {
            out[y * width + x] = 0.0f;
        }
    }
}
