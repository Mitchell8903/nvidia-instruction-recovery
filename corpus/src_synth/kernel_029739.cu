// task: Fast JFA propagation step (float, 1-pixel jump).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img: input image data, sizeX: width of the image, sizeY: height of the image
// bounds: img is a 2D array with bounds [0, sizeX-1] and [0, sizeY-1]
// launch: at least one block per row

extern "C" __global__ void kernel_entry(float* img, int sizeX, int sizeY) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeX) return;

    for (int y = 0; y < sizeY; ++y) {
        float val = img[y * sizeX + idx];
        if (val > 0.5f) {
            int left = max(0, idx - 1);
            int right = min(sizeX - 1, idx + 1);
            if (left < idx) img[y * sizeX + left] += val;
            if (right > idx) img[y * sizeY + right] += val; // Out-of-bounds read
        }
    }
}
