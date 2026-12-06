// task: Apply Gaussian smoothing 3x3 to a `float` level set function using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input level set function, out: smoothed output, width: image width, height: image height
// bounds: width > 2, height > 2
// launch: grid-stride loop over the image, block size (3,3)
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        __shared__ float sdata[3][3];

        sdata[threadIdx.y][threadIdx.x] = in[(y - 1) * width + x - 1];
        sdata[threadIdx.y][threadIdx.x + 1] = in[(y - 1) * width + x];
        sdata[threadIdx.y][threadIdx.x + 2] = in[(y - 1) * width + x + 1];
        sdata[threadIdx.y + 1][threadIdx.x] = in[y * width + x - 1];
        sdata[threadIdx.y + 1][threadIdx.x + 1] = in[y * width + x];
        sdata[threadIdx.y + 1][threadIdx.x + 2] = in[y * width + x + 1];
        sdata[threadIdx.y + 2][threadIdx.x] = in[(y + 1) * width + x - 1];
        sdata[threadIdx.y + 2][threadIdx.x + 1] = in[(y + 1) * width + x];
        sdata[threadIdx.y + 2][threadIdx.x + 2] = in[(y + 1) * width + x + 1];

        if (threadIdx.x < 3) {
            __syncthreads();
        }

        out[y * width + x] = 
            sdata[0][0] * 0.0625f + sdata[0][1] * 0.125f + sdata[0][2] * 0.0625f +
            sdata[1][0] * 0.125f + sdata[1][1] * 0.25f + sdata[1][2] * 0.125f +
            sdata[2][0] * 0.0625f + sdata[2][1] * 0.125f + sdata[2][2] * 0.0625f;
    }
}
