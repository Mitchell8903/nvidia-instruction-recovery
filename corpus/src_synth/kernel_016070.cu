// task: Apply 3D explicit advection of potential vorticity with double precision (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to potential vorticity grid, dx: grid spacing in x direction, dy: grid spacing in y direction, dz: grid spacing in z direction, dt: time step
// bounds: data is a 3D array of size (nx+2)x(ny+2)x(nz+2) with boundary padding of 1 cell on each side
// launch: the kernel should be launched with enough threads to cover all inner cells of the grid (nx*ny*nz)
extern "C" __global__ void kernel_entry(double *data, double dx, double dy, double dz, double dt) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix > 0 && ix < gridDim.x * blockDim.x - 1 &&
        iy > 0 && iy < gridDim.y * blockDim.y - 1 &&
        iz > 0 && iz < gridDim.z * blockDim.z - 1) {
        
        long long idx = ix + iy * (gridDim.x * blockDim.x) + iz * (gridDim.x * blockDim.x * gridDim.y * blockDim.y);
        double u = (data[idx + 1] - data[idx - 1]) / (2.0 * dx);
        double v = (data[idx + (gridDim.x * blockDim.x)] - data[idx - (gridDim.x * blockDim.x)]) / (2.0 * dy);
        double w = (data[idx + (gridDim.x * blockDim.x * gridDim.y * blockDim.y)] - data[idx - (gridDim.x * blockDim.x * gridDim.y * blockDim.y)]) / (2.0 * dz);

        long long idx_new = ix - static_cast<long long>(u * dt);
        long long iyi_new = iy - static_cast<long long>(v * dt);
        long long izi_new = iz - static_cast<long long>(w * dt);

        if (idx_new > 0 && idx_new < gridDim.x * blockDim.x - 1 &&
            iyi_new > 0 && iyi_new < gridDim.y * blockDim.y - 1 &&
            izi_new > 0 && izi_new < gridDim.z * blockDim.z - 1) {
            
            long long idx_new_total = idx_new + iyi_new * (gridDim.x * blockDim.x) + izi_new * (gridDim.x * blockDim.x * gridDim.y * blockDim.y);
            data[idx] = data[idx_new_total];
        }
    }
}
