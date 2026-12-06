// task: CT projection data normalization, float, flat-field and dark-field correction
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* proj_data, float* flat_field, float* dark_field, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        proj_data[idx] = (proj_data[idx] - dark_field[y]) / flat_field[x];
    }

    __syncthreads();
}
