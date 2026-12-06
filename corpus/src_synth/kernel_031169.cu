// task: Apply a taper (windowing function) to 2D seismic data, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* data,
    int width,
    int height,
    float* window) {

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * width + x;
    data[index] *= window[index]; // Removed atomicAdd
}
