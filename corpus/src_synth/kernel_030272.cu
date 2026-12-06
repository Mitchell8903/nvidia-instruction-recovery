// task: FDTD 3D Ex update with Berenger PML (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ex_in: input E_x field, ex_out: output E_x field, h: grid spacing, dt: time step, pml_width: width of PML region, pml_alpha: PML alpha parameter
// bounds: ex_in and ex_out are 3D arrays with dimensions (nx, ny, nz), where nx, ny, nz are multiples of blockDim.x, blockDim.y, blockDim.z respectively. pml_width is a constant.
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz

__device__ float update_pml(float val, int dir, int idx, int size, int width, float alpha) {
    if (dir == 0) { // left PML
        return val * (1.0f - alpha / (width - idx));
    } else if (dir == 1) { // right PML
        return val * (1.0f - alpha / (idx - size + width));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* ex_in, float* ex_out, float h, float dt, int nx, int ny, int nz, int pml_width, float pml_alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        float ex_val = ex_in[idz * ny * nx + idy * nx + idx];

        // Update E_x field with PML
        if (idx < pml_width) {
            ex_out[idz * ny * nx + idy * nx + idx] = update_pml(ex_val, 0, idx, nx, pml_width, pml_alpha);
        } else if (idx >= nx - pml_width) {
            ex_out[idz * ny * nx + idy * nx + idx] = update_pml(ex_val, 1, idx, nx, pml_width, pml_alpha);
        } else {
            ex_out[idz * ny * nx + idy * nx + idx] = ex_val;
        }
    }
}
