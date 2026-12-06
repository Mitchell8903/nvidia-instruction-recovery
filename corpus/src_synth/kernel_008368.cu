// task: Range filter (e.g., local max - local min) `uint8` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input data, out: output data, width: image width, height: image height
// bounds: width and height are positive integers
// launch: grid-stride loop with block size of 32x16

extern "C" __global__ void kernel_entry(const unsigned char* in, unsigned char* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ unsigned char sdata[32];
    sdata[threadIdx.x] = 0;

    // Load data into shared memory
    sdata[threadIdx.x] = in[y * width + x];

    __syncthreads();

    // Compute local max and min
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            sdata[threadIdx.x] = max(sdata[threadIdx.x], sdata[threadIdx.x + i]);
        }
        __syncthreads();
    }

    unsigned char local_max = sdata[0];

    for (int i = 1; i < blockDim.x / 2; i *= 2) {
        if (threadIdx.x < i) {
            sdata[threadIdx.x] = min(sdata[threadIdx.x], sdata[threadIdx.x + i]);
        }
        __syncthreads();
    }

    unsigned char local_min = sdata[0];

    // Compute and store the result
    out[y * width + x + 1] = local_max - local_min;  // Out-of-bounds write here
}
