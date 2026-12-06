// task: FEM compute D-field from E-field for non-linear material (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   e_field: float pointer to input electric field
// bounds: e_field is at least width * height * depth elements long
// launch: dynamic grid and block size

__device__ float nonlinear_function(float e) {
    return e * e; // Example non-linear function, replace with actual function
}

extern "C" __global__ void kernel_entry(float* e_field, float* d_field, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < width && idy < height && idz < depth) {
        int global_idx = idz * width * height + idy * width + idx;
        d_field[global_idx] = nonlinear_function(e_field[global_idx]); // Race condition here
    }
}
