// task: Determine the status of a face (boundary, internal, illegal) for `float`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input array of float values representing the face grid
//         x:  x-coordinate of the current element
//         y:  y-coordinate of the current element
//         nx: number of columns in the grid
//         ny: number of rows in the grid
// bounds: 0 <= x < nx, 0 <= y < ny
// launch: 1D block and grid with size (nx * ny, 1)

__device__ __forceinline__ int getFaceStatus(const float* in, int x, int y, int nx, int ny) {
    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        return 0; // boundary
    }
    return 1; // internal
}

extern "C" __global__ void kernel_entry(const float* in, int* out, int nx, int ny) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < nx * ny) {
        int x = idx % nx;
        int y = idx / nx;
        // Out-of-bounds write vulnerability
        out[idx + 1] = getFaceStatus(in, x, y, nx, ny);
    }
}
