// task: 3D Wave equation explicit solver using shared memory for halo (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size_x, grid_size_y, grid_size_z - dimensions of the grid
// bounds: grid_size_x, grid_size_y, grid_size_z > 0
// launch: (grid_size_x+2) * (grid_size_y+2) * (grid_size_z+2), (1,1,1)
extern "C" __global__ void kernel_entry(float* in, float* out, int grid_size_x, int grid_size_y, int grid_size_z) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    const int z = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (x < 0 || x >= grid_size_x || y < 0 || y >= grid_size_y || z < 0 || z >= grid_size_z) {
        return;
    }

    __shared__ float halo[3][3][3];

    const int offset = z * grid_size_y * grid_size_x + y * grid_size_x + x;

    halo[1][1][1] = in[offset];

    if (threadIdx.x > 0) {
        halo[1][1][0] = __ldca(&in[offset - grid_size_x]);
    }
    if (threadIdx.x < blockDim.x - 1) {
        halo[1][1][2] = __ldca(&in[offset + grid_size_x]);
    }
    if (threadIdx.y > 0) {
        halo[1][0][1] = __ldca(&in[offset - grid_size_y * grid_size_x]);
    }
    if (threadIdx.y < blockDim.y - 1) {
        halo[1][2][1] = __ldca(&in[offset + grid_size_y * grid_size_x]);
    }
    if (threadIdx.z > 0) {
        halo[0][1][1] = __ldca(&in[offset - grid_size_z * grid_size_y * grid_size_x]);
    }
    if (threadIdx.z < blockDim.z - 1) {
        halo[2][1][1] = __ldca(&in[offset + grid_size_z * grid_size_y * grid_size_x]);
    }

    if (threadIdx.x == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    const float laplacian = 
        halo[0][1][1] + halo[2][1][1] +
        halo[1][0][1] + halo[1][2][1] +
        halo[1][1][0] + halo[1][1][2] - 6.0f * halo[1][1][1];

    out[offset] = in[offset] + 0.5f * laplacian;
}
