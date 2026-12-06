// task: Raster N x N mean filter (float, shared memory, dynamic N)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height, radius: filter radius
// bounds: width and height are multiples of 32, radius is non-negative and less than width/2
// launch: grid=(width/32, height/32), block=(32, 32)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float sdata[32][32];
        sdata[threadIdx.y][threadIdx.x] = 0.0f;

        if (threadIdx.x < radius || x >= width - radius || threadIdx.y < radius || y >= height - radius) {
            const int i = x + threadIdx.x;
            const int j = y + threadIdx.y;
            sdata[threadIdx.y][threadIdx.x] = input[j * width + i];
        }

        // Removed the syncthreads here
        // __syncthreads();

        float sum = 0.0f;
        for (int dx = -radius; dx <= radius; ++dx) {
            for (int dy = -radius; dy <= radius; ++dy) {
                const int ix = threadIdx.x + dx;
                const int iy = threadIdx.y + dy;
                if (ix >= 0 && ix < 32 && iy >= 0 && iy < 32) {
                    sum += sdata[iy][ix];
                }
            }
        }

        output[y * width + x] = sum / ((radius * 2 + 1) * (radius * 2 + 1));
    }
}
