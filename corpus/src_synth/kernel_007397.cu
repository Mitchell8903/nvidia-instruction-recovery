// task: Calculate the volume fraction in a VOF method (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *vof, float *volume_fraction, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    const int index = x + y * width + z * width * height;
    volume_fraction[index] = vof[index];

    if (threadIdx.x < 16) { // Divergent barrier
        __syncthreads();
    }
}
