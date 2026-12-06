// task: Perform 3D IFFT YZ-plane transpose for float2 data
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_in: input data in YZ-plane transposed format, d_out: output data, sizeX: width of the 3D array, sizeY: height of the 2D YZ plane, sizeZ: depth of the 3D array
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: 1D grid with sizeX blocks and sizeY * sizeZ threads per block

__device__ float2 imul(float2 a, float b) {
    return make_float2(a.x * b, a.y * b);
}

extern "C" __global__ void kernel_entry(float2* d_in, float2* d_out, int sizeX, int sizeY, int sizeZ) {
    long long x = blockIdx.x;
    long long yz = blockIdx.y * blockDim.x + threadIdx.x;

    if (x >= sizeX || yz >= sizeY * sizeZ) return;

    int y = yz / sizeZ;
    int z = yz % sizeZ;

    float2 value = d_in[yz];
    for (int i = 1; i < sizeZ; ++i) {
        int idx = (y + i * sizeY + z * sizeX) % (sizeY * sizeZ);
        value.x += d_in[idx].x;
        value.y += d_in[idx].y;
    }
    value = imul(value, 1.0f / sizeZ);

    d_out[yz] = value; // Injected WAW race here
}
