// task: 5x5 Box blur `float` out-of-place using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_data    [input image data]
//         dst_data    [output image data]
//         width       [width of the image in pixels]
//         height      [height of the image in pixels]
// bounds: src_data is assumed to be padded with 2 rows and 2 columns of zeros
// launch: grid dimension (1, 1), block dimension (16, 16)

__device__ float box_blur(float* local, int width) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += local[(i + 1) * width + (j + 1)];
        }
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width, int height) {
    extern __shared__ float sdata[];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int row = idx / width;
        int col = idx % width;
        long long shared_idx = (threadIdx.y + 1) * (blockDim.x + 2) + (threadIdx.x + 1);
        sdata[shared_idx] = src_data[idx];
    }
    __syncthreads();

    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;
    float blurred_value = box_blur(sdata + (row * blockDim.x + col) * (blockDim.x + 2), width);
    dst_data[idx] = blurred_value; // WAW race here
}
