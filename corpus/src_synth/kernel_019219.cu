// task: Median-filtered SSD cost (uint8, 3x3 window, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, width: image width, height: image height
// bounds: width > 2, height > 2
// launch: threads per block (16, 16), grid size ((width + 15) / 16, (height + 15) / 16)

extern "C" __global__ void kernel_entry(const unsigned char* src, unsigned char* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        __shared__ unsigned char sdata[3][3];

        // Load data into shared memory
        sdata[threadIdx.y][threadIdx.x] = src[(y + threadIdx.y) * width + (x + threadIdx.x)];
        __syncthreads();

        // Calculate median SSD
        int ssd = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                unsigned char pixel = sdata[threadIdx.y + i][threadIdx.x + j]; // OOB read here
                ssd += abs((int)sdata[1][1] - (int)pixel);
            }
        }

        // Write result to output
        dst[y * width + x] = ssd;
    }
}
