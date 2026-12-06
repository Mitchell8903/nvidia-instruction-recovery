// task: Calculate vorticity from a 3D velocity field (float, central difference)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *u: input velocity field u component
//         float *v: input velocity field v component
//         float *w: input velocity field w component
//         float *vo: output vorticity field
// bounds: grid dimensions must be at least 3 in each dimension
// launch: threads per block should match grid dimensions

extern "C" __global__ void kernel_entry(
    const float *u, const float *v, const float *w, float *vo,
    int nx, int ny, int nz) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx > 0 && idx < nx - 1 &&
        idy > 0 && idy < ny - 1 &&
        idz > 0 && idz < nz - 1) {
        
        float du_dy = v[idz*nx*ny + idx*ny + idy + 1] - v[idz*nx*ny + idx*ny + idy - 1];
        float dv_dz = u[(idz+1)*nx*ny + idx*ny + idy] - u[(idz-1)*nx*ny + idx*ny + idy];
        float dw_dx = v[idz*nx*ny + (idx+1)*ny + idy] - v[idz*nx*ny + (idx-1)*ny + idy];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        vo[idz*nx*ny + idx*ny + idy] = du_dy - dv_dz;
    }
}
