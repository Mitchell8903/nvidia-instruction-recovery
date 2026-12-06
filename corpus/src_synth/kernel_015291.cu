// task: Apply `float` reconstruction scheme (e.g., PPM) for cell-centered data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f_out: output array of floats, f_in: input array of floats, nx: number of cells in x direction, ny: number of cells in y direction, nz: number of cells in z direction
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx + 16 - 1) / 16 * ((ny + 16 - 1) / 16) * ((nz + 16 - 1) / 16), (16, 16, 1)
extern "C" __global__ void kernel_entry(float* f_out, const float* f_in, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    int ix = i - 1;
    int iy = j - 1;
    int iz = k - 1;

    if (ix < 0) ix = 0;
    if (iy < 0) iy = 0;
    if (iz < 0) iz = 0;

    float f1 = f_in[iy * nx + ix];
    float f2 = f_in[(iy + 1) * nx + ix]; // OOB READ: should be (iy + 1 < ny ? (iy + 1) : ny - 1)
    float f3 = f_in[(iy + 1) * nx + (ix + 1)]; // OOB READ: should be (iy + 1 < ny && ix + 1 < nx ? (iy + 1) * nx + (ix + 1) : (ny - 1) * nx + (nx - 1))
    float f4 = f_in[iy * nx + (ix + 1)]; // OOB READ: should be (ix + 1 < nx ? iy * nx + (ix + 1) : (iy * nx + nx - 1))

    f_out[k * nx * ny + j * nx + i] = 0.5f * (f1 + f2 + f3 + f4);
}
