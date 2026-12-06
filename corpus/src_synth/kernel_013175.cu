// task: Rotate 3D volume data (nearest-neighbor, 90-degree increments) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   volume_data: input 3D volume data, float* (in)
//         output_data: output rotated 3D volume data, float* (out)
//         dim_x:       x dimension of the volume, int
//         dim_y:       y dimension of the volume, int
//         dim_z:       z dimension of the volume, int
// bounds: dim_x > 0, dim_y > 0, dim_z > 0
// launch: grid size (dim_y * dim_z, dim_x), block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float* volume_data, float* output_data, int dim_x, int dim_y, int dim_z) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= dim_x) return;

    long long y = blockIdx.y / dim_x;
    long long z = blockIdx.y % dim_x;

    float value = volume_data[z * dim_y * dim_x + y * dim_x + x];
    output_data[z * dim_y * dim_z + y * dim_z + x] = value;  // WAW race here
}
