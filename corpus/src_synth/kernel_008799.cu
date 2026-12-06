// task: 2D FFT magnitude calculation (float, from complex output)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <cuComplex.h>

__device__ float magnitude(cuComplex z) {
    return sqrtf(z.x * z.x + z.y * z.y);
}

extern "C" __global__ void kernel_entry(float* out, const cuComplex* in, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        out[y * width + x] = magnitude(in[y * width + x]); // WAW race here
    }
}
