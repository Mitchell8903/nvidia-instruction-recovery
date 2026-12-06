// task: Interpolate pressure from coarse to fine grid using prolongation operator (double, element-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coarse_data - input pressure data on coarse grid [float*]
//         fine_data   - output interpolated pressure data on fine grid [float*]
// bounds: coarse_grid_size must be a power of 2
// launch: (fine_grid_size + 15) / 16, 1, 1 for both grids; coarse_grid_size must be a multiple of warp size

__device__ float interpolate(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(const float* coarse_data, float* fine_data, int coarse_grid_size, int fine_grid_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (x < fine_grid_size) {
        int cx = x / 2; // Coarse grid index
        float t = fmodf(x, 2.0f); // Interpolation factor
        
        if (cx <= coarse_grid_size) { // Out-of-bounds write vulnerability introduced here
            fine_data[x] = interpolate(coarse_data[cx], coarse_data[min(cx + 1, coarse_grid_size - 1)], t);
        } else {
            fine_data[x] = fine_data[cx - 1]; // Boundary handling
        }
    }
}
