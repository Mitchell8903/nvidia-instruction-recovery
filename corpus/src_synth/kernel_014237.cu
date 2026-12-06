// task: 2D inverse Haar DWT using constant memory for filters (float, column-wise)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input data, dest: output data, width: image width, height: image height
// bounds: width and height must be powers of 2
// launch: grid dim (height/2, width/2), block dim (1, 1)

__constant__ float invHaarFilters[4] = {0.7071f, -0.7071f, 0.5f, 0.5f};

extern "C" __global__ void kernel_entry(float* src, float* dest, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    __shared__ float shared[4];
    shared[0] = src[idx - width];
    shared[1] = src[idx];
    shared[2] = src[idx + width];
    shared[3] = src[idx + 2 * width];

    dest[idx] = (shared[0] * invHaarFilters[0] + 
                shared[1] * invHaarFilters[1] +
                shared[2] * invHaarFilters[2] +
                shared[3] * invHaarFilters[3]);
}
