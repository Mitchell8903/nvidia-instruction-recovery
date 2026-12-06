// task: FDTD 3D pressure update with an absorbing layer defined by surface data (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* pressure,       // bounds: [0, nx][0, ny][0, nz]
    const float* absorption, // bounds: [0, nx-1][0, ny-1][0, nz-1]
    int nx, int ny, int nz
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return;

    __shared__ float s_pressure[16][16][2]; // shared memory for pressure updates

    int px = threadIdx.x;
    int py = threadIdx.y;
    int pz = (threadIdx.z % 2) * 8 + (threadIdx.z / 2);

    if (x - 1 >= 0 && x - 1 < nx) s_pressure[px][py][pz] = pressure[(x - 1) * ny * nz + y * nz + z];
    else s_pressure[px][py][pz] = 0.0f;

    __syncthreads();

    if (x + 1 < nx && x + 1 >= 0) {
        float new_value = pressure[x * ny * nz + y * nz + z] - absorption[x * ny * nz + y * nz + z];
        new_value -= s_pressure[px][py][pz] / 2.0f;
        if (x + 2 < nx && x + 2 >= 0) pressure[(x + 1) * ny * nz + y * nz + z] = new_value;
    }
}
