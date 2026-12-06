// task: Apply a `float` 7-point stencil for 3D advection using a centered difference scheme.
// injection_type: war_data_race

// args:   grid_x: size of x dimension, grid_y: size of y dimension, grid_z: size of z dimension,
//         in: input 4D array (float), out: output 4D array (float)
// bounds: grid dimensions must be positive integers
// launch: gridDim.x = ceil(grid_x/32), blockDim.x = 32;
//        gridDim.y = ceil(grid_y/32), blockDim.y = 32;
//        gridDim.z = ceil(grid_z/32), blockDim.z = 32;

extern "C" __global__ void kernel_entry(float* in, float* out, int grid_x, int grid_y, int grid_z) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < grid_x && y < grid_y && z < grid_z) {
        float sum = 0.0f;

        for (int i = -3; i <= 3; ++i) {
            long long nx = x + i;
            if (nx >= 0 && nx < grid_x) {
                sum += in[(z * grid_y + y) * grid_x + nx]; // Read
            }
        }

        out[z * grid_y + y] = sum / 7.0f; // Write

        __syncthreads(); // Missing barrier
    }
}
