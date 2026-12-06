// task: Integer Transform (IT) 4x4 for HEVC (int16 coefficients)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input int16 data, dst: output int16 data, width: image width in pixels
// bounds: width must be a multiple of 4
// launch: gridDim.x = (width + 3) / 4, blockDim.x = 4

__device__ __forceinline__ int16_t transform(int16_t a, int16_t b, int16_t c, int16_t d) {
    return ((a * 2085) + (b * 2959) + (c * -1477) + (d * -380)) >> 12;
}

extern "C" __global__ void kernel_entry(int16_t* src, int16_t* dst, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    int16_t a = src[idx * 4];
    int16_t b = src[idx * 4 + 1];
    int16_t c = src[idx * 4 + 2];
    int16_t d = src[idx * 4 + 3];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    dst[idx] = transform(a, b, c, d);
}
