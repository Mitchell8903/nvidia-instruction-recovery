// task: Compute per-vertex normal from a 3D scalar field gradient using texture sampling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input 3D scalar field, nx, ny, nz - dimensions of the grid, tx, ty, tz - texture coordinates at vertex
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx + tx - 1) / tx * (ny + ty - 1) / ty * (nz + tz - 1) / tz

extern "C" __global__ void kernel_entry(float* data, int nx, int ny, int nz, float* normals, float tx, float ty, float tz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;

        // Sample the gradient in x-direction
        if (x > 0) {
            dx += data[(z * nx + y) * ny + x - 1] - data[(z * nx + y) * ny + x];
        }
        if (x < nx - 1) {
            dx += data[(z * nx + y) * ny + x + 1] - data[(z * nx + y) * ny + x];
        }

        // Sample the gradient in y-direction
        if (y > 0) {
            dy += data[(z * nx + y - 1) * ny + x] - data[(z * nx + y) * ny + x];
        }
        if (y < ny - 1) {
            dy += data[(z * nx + y + 1) * ny + x] - data[(z * nx + y) * ny + x];
        }

        // Sample the gradient in z-direction
        if (z > 0) {
            dz += data[(z - 1) * nx * ny + y * nx + x] - data[z * nx * ny + y * nx + x];
        }
        if (z < nz - 1) {
            dz += data[(z + 1) * nx * ny + y * nx + x] - data[z * nx * ny + y * nx + x];
        }

        // Normalize the gradient
        float norm = sqrtf(dx * dx + dy * dy + dz * dz);
        if (norm > 0.0f) {
            normals[(z * nx + y) * ny + x] = dx / norm;
            normals[(z * nx + y) * ny + x + 1] = dy / norm;
            normals[(z * nx + y) * ny + x + 2] = dz / norm;
        } else {
            normals[(z * nx + y) * ny + x] = 0.0f;
            normals[(z * nx + y) * ny + x + 1] = 0.0f;
            normals[(z * nx + y) * ny + x + 2] = 0.0f;
        }
    }

    __syncthreads(); // Injected barrier divergence
}
