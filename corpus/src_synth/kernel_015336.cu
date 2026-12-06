// task: Apply `double` reflecting boundary conditions for a 3D grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input/output 3D grid, dimX: width, dimY: height, dimZ: depth
// bounds: dimX > 0, dimY > 0, dimZ > 0
// launch: 1 block per pixel, linearized grid

__device__ double reflect(double value) {
    return -value;
}

extern "C" __global__ void kernel_entry(double* data, int dimX, int dimY, int dimZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dimX * dimY * dimZ) {
        int x = idx % dimX;
        int y = (idx / dimX) % dimY;
        int z = idx / (dimX * dimY);

        // Reflect boundary conditions
        double new_value = data[idx];
        if (x == 0 || x == dimX - 1) new_value = reflect(new_value);
        if (y == 0 || y == dimY - 1) new_value = reflect(new_value);
        if (z == 0 || z == dimZ - 1) new_value = reflect(new_value);

        data[idx] = new_value;

        // Divergent barrier
        if (x < dimX / 2) { __syncthreads(); }
    }
}
