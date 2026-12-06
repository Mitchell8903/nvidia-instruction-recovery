// task: FDTD 3D Ez update (half precision)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   Ez_in: input electric field Ez, Ez_out: output electric field Ez, dx: grid spacing in x direction, dy: grid spacing in y direction, dz: grid spacing in z direction, dt: time step, c: speed of light, alpha: absorption coefficient
// bounds: 0 <= ix < nx, 0 <= iy < ny, 0 <= iz < nz
// launch: (nx+1) x (ny+1) x (nz+1)

extern "C" __global__ void kernel_entry(float* Ez_in, float* Ez_out, float dx, float dy, float dz, float dt, float c, float alpha) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= 1 && ix < gridDim.x - 1 && iy >= 1 && iy < gridDim.y - 1 && iz >= 1 && iz < gridDim.z - 1) {
        float dEz_x = Ez_in[(iz*gridDim.y + iy)*gridDim.x + ix + 1] - Ez_in[(iz*gridDim.y + iy)*gridDim.x + ix - 1];
        float dEz_y = Ez_in[(iz*gridDim.y + iy + 1)*gridDim.x + ix] - Ez_in[(iz*gridDim.y + iy - 1)*gridDim.x + ix];
        float dEz_z = Ez_in[((iz + 1)*gridDim.y + iy)*gridDim.x + ix] - Ez_in[((iz - 1)*gridDim.y + iy)*gridDim.x + ix];

        Ez_out[(iz*gridDim.y + iy)*gridDim.x + ix] = dEz_x + dEz_y + dEz_z; // WAW race here
    }
}
