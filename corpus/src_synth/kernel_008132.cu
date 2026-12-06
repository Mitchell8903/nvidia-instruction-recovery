// task: Threshold 16-bit unsigned integer (ushort) image
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img: input 16-bit unsigned integer image, threshold: scalar threshold value for comparison
// bounds: width and height are positive integers; img points to valid memory of size width * height * sizeof(ushort)
// launch: grid-stride loop, block size (16, 16), no dynamic memory allocation

extern "C" __global__ void kernel_entry(ushort* img, ushort threshold, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long linearIdx = idy * width + idx;
        if (img[linearIdx] > threshold) {
            img[linearIdx] = 65535; // Set to maximum value
        } else {
            img[linearIdx] = 0; // Set to minimum value
        }
    }
}
