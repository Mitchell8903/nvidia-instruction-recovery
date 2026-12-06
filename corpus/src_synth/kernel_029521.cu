// task: Detect and flag isolated vertices in a mesh (uchar)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mesh: pointer to the mesh data (unsigned char)
// bounds: mesh size is (width, height, depth), each dimension is at least 1
// launch: any valid launch config

__device__ bool is_isolated(const unsigned char* mesh, long long x, long long y, long long z, int width, int height, int depth) {
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                long long nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    if (mesh[nx * width * height + ny * width + nz] != 0) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(const unsigned char* mesh, unsigned char* flags, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        flags[x * width * height + y * width + z] = is_isolated(mesh, x, y, z, width, height, depth);
    }
}
