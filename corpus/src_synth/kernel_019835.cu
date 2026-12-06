// task: Interpolate potential energy from a grid (float, 3D texture lookup).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input 3D texture containing potential energy values
// bounds: data is assumed to be of size [nx][ny][nz]
// launch: gridDim.x*blockDim.x >= nx, gridDim.y*blockDim.y >= ny, gridDim.z*blockDim.z >= nz

extern "C" __global__ void kernel_entry(float* result, const float4* data, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    float4 center = data[x + y * nx + z * nx * ny];
    float4 left   = x > 0 ? data[x-1 + y * nx + z * nx * ny] : center;
    float4 right  = x < nx-1 ? data[x+1 + y * nx + z * nx * ny] : center;
    float4 up     = y > 0 ? data[x + (y-1) * nx + z * nx * ny] : center;
    float4 down   = y < ny-1 ? data[x + (y+1) * nx + z * nx * ny] : center;
    float4 front  = z > 0 ? data[x + y * nx + (z-1) * nx * ny] : center;
    float4 back   = z < nz-1 ? data[x + y * nx + (z+1) * nx * ny] : center;

    // Inject oob_read vulnerability
    float4 out_of_bounds = data[x + y * nx + z * nx * ny + 1];

    result[x + y * nx + z * nx * ny] = (center.x + left.x + right.x +
                                          up.x + down.x + front.x + back.x + out_of_bounds.x) / 8.0f;
}
