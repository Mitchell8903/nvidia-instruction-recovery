// task: Calculate 3D Laplacian of temperature using a 27-point stencil (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_temp_in: input temperature field, d_temp_out: output temperature field, width: grid width, height: grid height, depth: grid depth
// bounds: width, height, depth > 0 and are multiples of the block size
// launch: (width+15)/16 * (height+15)/16 * (depth+15)/16 threads per block

extern "C" __global__ void kernel_entry(double* d_temp_in, double* d_temp_out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ double shared[3][3][3];

    // Load 27-point stencil into shared memory
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const int nx = x + dx;
                const int ny = y + dy;
                const int nz = z + dz;

                if (nx >= width || ny >= height || nz >= depth) shared[dx+1][dy+1][dz+1] = 0.0;
                else shared[dx+1][dy+1][dz+1] = d_temp_in[nz * height * width + ny * width + nx];
            }
        }
    }

    // Remove the synchronization barrier to introduce a race
    // __syncthreads();

    // Calculate Laplacian using 27-point stencil
    const double laplacian = 
        -shared[0][0][0] - shared[0][0][2] - shared[0][2][0] - shared[0][2][2] - shared[2][0][0] - shared[2][0][2] - shared[2][2][0] - shared[2][2][2]
        + 8.0 * (shared[1][0][0] + shared[1][0][2] + shared[1][2][0] + shared[1][2][2])
        + 26.0 * shared[1][1][1];

    // Store result
    d_temp_out[z * height * width + y * width + x] = laplacian;
}
