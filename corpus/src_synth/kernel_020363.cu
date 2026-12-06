// task: Update a 3D grid with the Laplacian of a scalar field (float, finite difference, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f_in: input scalar field, f_out: output scalar field
// bounds: f_in and f_out are 3D grids of size N x M x K
// launch: (N+2)x(M+2)x(K+2) grid with (1x1x1) block

__device__ float laplacian(float* __restrict__ f, int x, int y, int z, int width, int height, int depth) {
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1 && z > 0 && z < depth - 1) {
        return (
            f[(z-1)*width*height + y*width + x] +
            f[(z+1)*width*height + y*width + x] +
            f[z*width*height + (y-1)*width + x] +
            f[z*width*height + (y+1)*width + x] +
            f[z*width*height + y*width + (x-1)] +
            f[z*width*height + y*width + (x+1)]
        ) - 6.0f * f[z*width*height + y*width + x];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* __restrict__ f_in, float* __restrict__ f_out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    const int z = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (x >= 0 && x < width - 2 && y >= 0 && y < height - 2 && z >= 0 && z < depth - 2) {
        if (threadIdx.x < 4) { __syncthreads(); } // Introduce barrier divergence
        f_out[z*height*width + y*width + x] = laplacian(f_in, x, y, z, width, height, depth);
    }
}
