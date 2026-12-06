// task: FDTD 2D update with absorbing layer impedance calculation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   Ex[output]: electric field x component
//         Ey[output]: electric field y component
//         Hz[output]: magnetic field z component
//         dx, dy, dz: grid spacing in x, y, and z directions
//         dt: time step
//         imp[input]: impedance values
// bounds: Ex, Ey, Hz are 2D arrays of size (nx+1) x (ny+1)
// launch: gridDim.x = (nx + 1 - 2*padX + blockDim.x - 1) / blockDim.x + padX
//         gridDim.y = (ny + 1 - 2*padY + blockDim.y - 1) / blockDim.y + padY
//         blockDim.x and blockDim.y must be powers of 2

extern "C" __global__ void kernel_entry(float *Ex, float *Ey, float *Hz,
                                       float dx, float dy, float dz, float dt,
                                       const float *imp) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (ix < 1 || ix >= gridDim.x * blockDim.x - 1 || iy < 1 || iy >= gridDim.y * blockDim.y - 1) {
        return;
    }

    int idx = ix + iy * (gridDim.x * blockDim.x);

    // Update Ex, Ey, Hz
    float divE = (Ex[idx + blockDim.x] - Ex[idx]) / dx + (Ey[idx + 1] - Ey[idx]) / dy; // OOB READ here: Ey[idx + 1]
    Hz[idx] -= dt * divE;

    float curlHx = (Hz[idx + blockDim.x] - Hz[idx]) / dx;
    float curlHy = (Hz[idx + 1] - Hz[idx]) / dy;
    Ex[idx] += dt * curlHx * imp[idx];
    Ey[idx] += dt * curlHy * imp[idx];
}
