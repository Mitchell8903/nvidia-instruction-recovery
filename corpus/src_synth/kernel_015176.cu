// task: Update `double` electromagnetic fields on a Yee grid using FDTD scheme.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Ex[double*]: electric field x component, Ey[double*]: electric field y component, Ez[double*]: electric field z component,
// bounds: Ex and Ey arrays have dimensions [nx][ny], Ez array has dimensions [nx-1][ny]
// launch: blockDim.x >= 2, blockDim.y >= 2
extern "C" __global__ void kernel_entry(double* Ex, double* Ey, double* Ez) {
    const int nx = gridDim.x * blockDim.x;
    const int ny = gridDim.y * blockDim.y;
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx < nx && idy < ny) {
        // Calculate electric field values using FDTD scheme
        Ex[idy * nx + idx] += 0.5 * (Ey[idy * nx + idx + 1] - Ey[idy * nx + idx]); // Removed __syncthreads()
        __syncthreads(); // Added here instead of after the write
        Ey[idy * nx + idx] += 0.5 * (Ex[(idy + 1) * nx + idx] - Ex[idy * nx + idx]);
        Ez[idx * ny + idy] += 0.5 * (Ey[idx * ny + idy] - Ey[idx * ny + idy - 1]);
    }
}
