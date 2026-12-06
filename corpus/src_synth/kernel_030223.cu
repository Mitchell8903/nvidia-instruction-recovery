// task: FDTD 3D Ey update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Ey: pointer to 3D array of electric field y component, dimx: x dimension, dimy: y dimension, dimz: z dimension
// bounds: 0 <= i < dimx, 0 <= j < dimy, 0 <= k < dimz
// launch: grid stride loop with dimx blocks in x, dimy threads in y, and dimz threads in z

extern "C" __global__ void kernel_entry(float* Ey, int dimx, int dimy, int dimz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= dimx || j >= dimy || k >= dimz) return;

    // Example Ey update operation
    float newEy = Ey[i * dimy * dimz + j * dimz + k] * 0.9f; // Simple example, replace with actual FDTD logic

    Ey[i * dimy * dimz + j * dimz + k] = newEy; // Race condition here
}
