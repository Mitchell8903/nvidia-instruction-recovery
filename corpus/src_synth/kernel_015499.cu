// task: Compute `int` mask for land-sea areas from topography data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_topo: pointer to input 2D array of elevation data (float)
//         d_mask: pointer to output 2D array of mask values (int)
//         nx, ny: dimensions of the input and output arrays
// bounds: assumes valid pointers and positive dimensions
// launch: 1D block configuration, linearized grid stride loop

extern "C" __global__ void kernel_entry(const float* d_topo, int* d_mask, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;

    const int x = idx % nx;
    const int y = idx / nx;

    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        d_mask[idx] = 0; // boundary condition
    } else {
        const float elevation = d_topo[idx + 1]; // out-of-bounds read
        if (elevation < 0.0f) {
            d_mask[idx] = 1; // sea
        } else {
            d_mask[idx] = 2; // land
        }
    }
}
