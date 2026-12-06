// task: Compute flow magnitude (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input velocity component in x-direction, v: input velocity component in y-direction
// bounds: grid size is at least 1x1, indices are within bounds [0, grid_size - 1]
// launch: minimum grid size is (1, 1), block size is (block_width, block_height)
extern "C" __global__ void kernel_entry(char* u, char* v, char* output, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= grid_size && idy < grid_size) {  // Out-of-bounds write vulnerability
        float ux = static_cast<float>(u[idy * grid_size + idx]);
        float uy = static_cast<float>(v[idy * grid_size + idx]);

        float magnitude = sqrtf(ux * ux + uy * uy);
        output[idy * grid_size + idx] = static_cast<char>(magnitude);
    }
}
