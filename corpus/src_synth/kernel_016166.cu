// task: Calculate 3D perturbation pressure from a hydrostatic base state (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   press: double pointer to output pressure field, hydrobase: double pointer to hydrostatic base state, height: int array of heights, gridsize: int 3D grid size, nheights: int number of height levels
// bounds: press and hydrobase are at least gridsize^3 in size, height is at least nheights+1 in length
// launch: gridDim.x * blockDim.x = gridsize.x, gridDim.y * blockDim.y = gridsize.y, gridDim.z * blockDim.z = gridsize.z

extern "C" __global__ void kernel_entry(double* press, const double* hydrobase, const int* height, int gridsize, int nheights) {
    long long idx = (blockIdx.z * gridsize + blockIdx.y) * gridsize + blockIdx.x;
    if (idx >= gridsize * gridsize * gridsize) return;

    int x = idx % gridsize;
    int y = (idx / gridsize) % gridsize;
    int z = idx / (gridsize * gridsize);

    double perturbation = 0.0;
    for (int h = 1; h <= nheights; ++h) {
        if (z == height[h] - 1) {
            __syncthreads(); // Add missing syncthreads here
            perturbation += hydrobase[(height[h-1] - 1) * gridsize * gridsize + y * gridsize + x];
        }
    }

    press[idx] = perturbation;
}
