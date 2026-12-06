// task: Convert 3D grid coordinates to a 1D index (int3, int)
// injection_type: waw_data_race

// args:   input_grid_dimx: x dimension of the 3D grid
//         input_grid_dimy: y dimension of the 3D grid
//         input_grid_dimz: z dimension of the 3D grid
// bounds: 0 <= x < input_grid_dimx, 0 <= y < input_grid_dimy, 0 <= z < input_grid_dimz
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(const int* input_grid_dimx, const int* input_grid_dimy, const int* input_grid_dimz, int* output_index) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < *input_grid_dimx && y < *input_grid_dimy && z < *input_grid_dimz) {
        long long linear_index = ((long long)z * *input_grid_dimy + y) * *input_grid_dimx + x;
        output_index[linear_index] = threadIdx.x;  // Non-atomic write instead of atomicAdd
    }
}
