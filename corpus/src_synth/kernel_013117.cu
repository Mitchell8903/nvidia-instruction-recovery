// task: Volume ray casting for minimum intensity projection (MinIP) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   volume_data: pointer to 3D volume data, float* 
//         dimensions: dimensions of the volume, int[3]
//         origin: ray origin, float[3] 
//         direction: ray direction, float[3] 
//         min_intensity: minimum intensity for projection, float
// bounds: volume_data points to a 3D array of floats, dimensions is [3], origin and direction are normalized vectors
// launch: grid size (1,1,1), block size (1,1,1)
extern "C" __global__ void kernel_entry(float* volume_data, int* dimensions, float* origin, float* direction, float* min_intensity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimensions[0] || y >= dimensions[1] || z >= dimensions[2]) {
        return;
    }

    float intensity = volume_data[z * dimensions[0] * dimensions[1] + y * dimensions[0] + x];
    min_intensity[0] = fmin(min_intensity[0], intensity);  // WAW race: multiple threads write to the same memory address
}
