// task: SPH particle density calculation with a background density (float, external field).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *density - output density array
// bounds: 1 <= width, height, depth
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth
extern "C" __global__ void kernel_entry(float *density, const float *background_density, int width, int height, int depth, float h) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long idx = x + y * width + z * width * height;

    density[idx] = background_density[1]; // OOB read here
}
