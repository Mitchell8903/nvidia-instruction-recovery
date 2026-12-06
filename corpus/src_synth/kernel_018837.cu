// task: Apply a 3x3 checkerboard dilation filter to a binary mask
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mask: input binary mask, output: output binary mask, width: width of the image, height: height of the image
// bounds: width and height must be multiples of 16
// launch: grid stride loop with block size (16, 16)
extern "C" __global__ void kernel_entry(char* mask, char* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        bool isSet = false;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long nx = x + i;
                long long ny = y + j;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && mask[ny * width + nx]) {
                    isSet = true;
                    break;
                }
            }

            if (isSet) break;
        }

        output[y * width + x] = isSet ? 1 : 0; // Removed __syncthreads()
    }
}
