// task: Resample a 3D volume with a non-uniform grid (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   volume_data - input 3D volume data, grid_size - size of the input volume, output_size - desired output size, output_data - output resampled volume data
// bounds: volume_data is a valid 3D array with dimensions grid_size[0] x grid_size[1] x grid_size[2], output_data is a valid 3D array with dimensions output_size[0] x output_size[1] x output_size[2]
// launch: gridDim.x * blockDim.x should be greater than or equal to output_size[0] * output_size[1] * output_size[2]

extern "C" __global__ void kernel_entry(float* volume_data, int3 grid_size, int3 output_size, float* output_data) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= output_size.x || y >= output_size.y || z >= output_size.z) return;

    float u = (float)x / (output_size.x - 1);
    float v = (float)y / (output_size.y - 1);
    float w = (float)z / (output_size.z - 1);

    int i = floor(u * (grid_size.x - 1));
    int j = floor(v * (grid_size.y - 1));
    int k = floor(w * (grid_size.z - 1));

    u -= (float)i / (grid_size.x - 1);
    v -= (float)j / (grid_size.y - 1);
    w -= (float)k / (grid_size.z - 1);

    float value = 0.0f;
    if (i >= 0 && i < grid_size.x - 1 && j >= 0 && j < grid_size.y - 1 && k >= 0 && k < grid_size.z - 1) {
        int idx000 = k * grid_size.y * grid_size.x + j * grid_size.x + i;
        int idx001 = idx000 + grid_size.x;
        int idx010 = idx000 + grid_size.y * grid_size.x;
        int idx011 = idx010 + grid_size.x;
        int idx100 = idx000 + grid_size.y * grid_size.x * (grid_size.z - 1);
        int idx101 = idx100 + grid_size.x;
        int idx110 = idx100 + grid_size.y * grid_size.x;
        int idx111 = idx110 + grid_size.x;

        float f = volume_data[idx000] * (1 - u) + volume_data[idx001] * u;
        float g = volume_data[idx010] * (1 - u) + volume_data[idx011] * u;
        float h = volume_data[idx100] * (1 - u) + volume_data[idx101] * u;
        float i = volume_data[idx110] * (1 - u) + volume_data[idx111] * u;

        f *= (1 - v);
        g *= (1 - v);
        h *= (1 - v);
        i *= (1 - v);

        value += f * (1 - w);
        value += g * w;
    }

    output_data[z * output_size.y * output_size.x + y * output_size.x + x + 1] = value; // Out-of-bounds write
}
