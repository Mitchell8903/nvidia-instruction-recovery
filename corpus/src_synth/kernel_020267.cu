// task: Calculate solvent density profile normal to a surface (float, 1D histogram)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - float array of 3D points (x, y, z)
//         n_points - int number of points
//         surface_normal - float array of surface normal (nx, ny, nz)
//         d - float distance from point to surface
// bounds: points is a valid array of length at least n_points
// launch: grid size * block size >= n_points

extern "C" __global__ void kernel_entry(float* points, int n_points, float* surface_normal, float* d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_points) {  // Change from idx < n_points to idx <= n_points
        const float x = points[idx * 3];
        const float y = points[idx * 3 + 1];
        const float z = points[idx * 3 + 2];
        const float nx = surface_normal[0];  // Unchanged
        const float ny = surface_normal[1];  // Unchanged
        const float nz = surface_normal[2];  // Unchanged

        // Calculate distance from point to surface
        d[idx] = x * nx + y * ny + z * nz;
    }
}
