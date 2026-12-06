// task: Evaluate longwave radiation absorption by `double` clouds.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cloud_data: pointer to cloud data
// bounds: cloud_data points to a 2D array of doubles with dimensions [nx][ny]
// launch: kernel must be launched with gridDim.x * blockDim.x >= nx and gridDim.y * blockDim.y >= ny

extern "C" __global__ void kernel_entry(double* cloud_data, int nx, int ny) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iy < ny) {
        // Example operation: square each element
        double value = cloud_data[iy * nx + ix];
        cloud_data[iy * nx + ix] *= cloud_data[iy * nx + ix];
    }
}
