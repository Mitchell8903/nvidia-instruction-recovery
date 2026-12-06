// task: Disparity hole filling by nearest valid neighbor (int16)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgWidth: width of the input image
// bounds: 0 <= x < imgWidth, 0 <= y < imgHeight, imgHeight is a multiple of blockDim.y
// launch: gridDim.x * blockDim.x >= imgWidth, gridDim.y = (imgHeight + blockDim.y - 1) / blockDim.y

__device__ __forceinline__ int16_t getPixel(int16_t* img, int x, int y, int width) {
    if (x >= 0 && x < width && y >= 0 && y < blockDim.y * gridDim.y) {
        return img[y * width + x];
    }
    return -1; // Return invalid value for out-of-bounds access
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int imgWidth, int imgHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imgWidth || y >= imgHeight) return;

    int16_t val = getPixel(input, x, y, imgWidth);
    if (val != -1) {
        output[y * imgWidth + x] = val; // Original line
    } else {
        for (int dx = -blockDim.x; dx <= blockDim.x; ++dx) {
            int nx = x + dx;
            if (nx >= 0 && nx < imgWidth) {
                val = getPixel(input, nx, y, imgWidth);
                if (val != -1) {
                    output[y * imgWidth + nx] = val; // Modified line: out of bounds write
                    break;
                }
            }
        }
    }

    __syncthreads();
}
