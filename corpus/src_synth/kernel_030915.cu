// task: 3D Acoustic FDM 7-point stencil, double precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: double pointer to the input data array
// bounds: input is assumed to be a 3D array with dimensions [nx][ny][nz]
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ void stencil(double* input, double* output, int ix, int iy, int iz, int nx, int ny, int nz) {
    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return;

    double val = 0.0;
    val += input[(ix-1)*ny*nz + iy*nz + iz] * -1.0;
    val += input[ix*ny*nz + (iy-1)*nz + iz] * -1.0;
    val += input[(ix+1)*ny*nz + iy*nz + iz] * 2.0;
    val += input[ix*ny*nz + (iy+1)*nz + iz] * 2.0;
    val += input[(ix-1)*ny*nz + (iy-1)*nz + iz] * -1.0;
    val += input[(ix-1)*ny*nz + (iy+1)*nz + iz] * -1.0;
    val += input[(ix+1)*ny*nz + (iy-1)*nz + iz] * -1.0;
    val += input[(ix+1)*ny*nz + (iy+1)*nz + iz] * -1.0;

    output[ix*ny*nz + iy*nz + iz] = val;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int nx, int ny, int nz) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    stencil(input, output, ix, iy, iz, nx, ny, nz);
}
