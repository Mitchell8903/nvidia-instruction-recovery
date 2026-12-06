// task: Tricubic 3D interpolation where lookup points are stored in global memory (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output: float pointer to store interpolated values, 
//         data: float4 pointer to store tricubic grid data, 
//         pos:  float3 pointer to store interpolation positions,
//         dim:  int3 grid dimensions (x, y, z),
// bounds: data is a 4D array of floats with dimensions (dim.x+2, dim.y+2, dim.z+2), 
// launch: 1D block and grid sizes should match the spatial dimensions
extern "C" __global__ void kernel_entry(float *output, const float4 *data, const float3 *pos, int3 dim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dim.x || y >= dim.y || z >= dim.z) return;

    float3 p = pos[z * dim.y * dim.x + y * dim.x + x];
    float px = p.x, py = p.y, pz = p.z;

    int xi = floor(px);
    int yi = floor(py);
    int zi = floor(pz);

    float tx = px - xi;
    float ty = py - yi;
    float tz = pz - zi;

    float4 q000 = data[(zi + 1) * (dim.y + 2) * (dim.x + 2) + (yi + 1) * (dim.x + 2) + xi + 1];
    float4 q001 = data[(zi + 1) * (dim.y + 2) * (dim.x + 2) + (yi + 1) * (dim.x + 2) + xi + 2];
    float4 q010 = data[(zi + 1) * (dim.y + 2) * (dim.x + 2) + (yi + 2) * (dim.x + 2) + xi + 1];
    float4 q011 = data[(zi + 1) * (dim.y + 2) * (dim.x + 2) + (yi + 2) * (dim.x + 2) + xi + 2];
    float4 q100 = data[zi * (dim.y + 2) * (dim.x + 2) + (yi + 1) * (dim.x + 2) + xi + 1];
    float4 q101 = data[zi * (dim.y + 2) * (dim.x + 2) + (yi + 1) * (dim.x + 2) + xi + 2];
    float4 q110 = data[zi * (dim.y + 2) * (dim.x + 2) + (yi + 2) * (dim.x + 2) + xi + 1];
    float4 q111 = data[zi * (dim.y + 2) * (dim.x + 2) + (yi + 2) * (dim.x + 2) + xi + 2];

    float w00 = (1 - tx) * (1 - ty) * (1 - tz);
    float w01 = (1 - tx) * (1 - ty) * tz;
    float w10 = (1 - tx) * ty * (1 - tz);
    float w11 = (1 - tx) * ty * tz;
    float w20 = tx * (1 - ty) * (1 - tz);
    float w21 = tx * (1 - ty) * tz;

    // Injected WAW race
    output[z * dim.y * dim.x + y * dim.x + x] =
        q000.w * w00 + q001.w * w01 + q010.w * w10 + q011.w * w11 +
        q100.w * w20 + q101.w * w21;
}
