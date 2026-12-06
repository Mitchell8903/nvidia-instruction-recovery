// task: Canny edge detector: Non-maximum suppression (fused with direction) `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image, out: output image, dir: gradient directions, mag: gradient magnitudes
// bounds: in and out must be 2D images of the same dimensions; dir and mag must have the same dimensions as in/out
// launch: 1D grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* __restrict__ in, float* __restrict__ out, char* __restrict__ dir, float* __restrict__ mag) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Bounds-check for neighboring pixels
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        out[idx] = in[idx];
        return;
    }

    float currentMag = mag[idx];

    char direction = dir[idx];

    int dx, dy;

    // Determine the direction of the gradient
    switch (direction) {
        case 0: dx = -1; dy = 0; break; // left
        case 1: dx = -1; dy = -1; break; // top-left
        case 2: dx = 0; dy = -1; break; // top
        case 3: dx = 1; dy = -1; break; // top-right
        case 4: dx = 1; dy = 0; break; // right
        case 5: dx = 1; dy = 1; break; // bottom-right
        case 6: dx = 0; dy = 1; break; // bottom
        case 7: dx = -1; dy = 1; break; // bottom-left
    }

    float neighborMag;

    // Non-maximum suppression based on the direction of the gradient
    switch (direction) {
        case 0: neighborMag = fmaxf(mag[idx - 1], mag[idx + 1]); break;
        case 1: neighborMag = fmaxf(mag[idx - width - 1], mag[idx + width + 1]); break;
        case 2: neighborMag = fmaxf(mag[idx - width], mag[idx + width]); break;
        case 3: neighborMag = fmaxf(mag[idx - width + 1], mag[idx + width - 1]); break;
        case 4: neighborMag = fmaxf(mag[idx - 1], mag[idx + 1]); break;
        case 5: neighborMag = fmaxf(mag[idx - width + 1], mag[idx + width + 1]); break;
        case 6: neighborMag = fmaxf(mag[idx - width], mag[idx + width]); break;
        case 7: neighborMag = fmaxf(mag[idx - width - 1], mag[idx + width - 1]); break;
    }

    if (currentMag > neighborMag) {
        out[idx] = currentMag;
    } else {
        out[idx] = 0.0f;
    }
}
