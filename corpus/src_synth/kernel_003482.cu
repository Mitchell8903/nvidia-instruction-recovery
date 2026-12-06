// task: Accumulate radiance to a double-precision pixel buffer (double4, atomic add)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out: output pixel buffer, in: input radiance buffer, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: blockIdx.x * blockDim.x + threadIdx.x must be less than width and gridDim.x * blockDim.x must be at least width

extern "C" __global__ void kernel_entry(double4* out, const double4* in, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height) return;

    int index = y * width + x;
    atomicAdd(&out[index].x, in[index].x);
    atomicAdd(&out[index].w, in[index].w); // swapped write and read
    atomicAdd(&out[index].y, in[index].y);
    atomicAdd(&out[index].z, in[index].z);
}
