// task: Unpack int16 data to float for computation on a 3D grid (int16, float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float int16_to_float(int16_t value) {
    return static_cast<float>(value) * (1.0f / 32768.0f);
}

extern "C" __global__ void kernel_entry(float* out, const int16_t* in, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z;

    if (x < 0 || x >= width || y >= height || z >= depth) return;

    out[z * width * height + y * width + x + 1] = int16_to_float(in[z * width * height + y * width + x]);
}
