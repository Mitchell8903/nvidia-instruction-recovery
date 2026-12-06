// task: 3D JFA propagation step with integer fixed-point coordinates.
// injection_type: war_data_race

// args:   jfa_data: input JFA data, grid_size: dimensions of the 3D grid, num_points: number of points in the dataset
// bounds: jfa_data is a pointer to valid memory, grid_size and num_points are non-negative integers
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(float* jfa_data, int grid_size, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const int x = static_cast<int>(jfa_data[idx * 3] * grid_size);
    const int y = static_cast<int>(jfa_data[idx * 3 + 1] * grid_size);
    const int z = static_cast<int>(jfa_data[idx * 3 + 2] * grid_size);

    if (x < 0 || x >= grid_size || y < 0 || y >= grid_size || z < 0 || z >= grid_size) return;

    // Perform JFA propagation step here
    __syncthreads(); // Add synchronization barrier to prevent WAR race
    jfa_data[idx * 3] = static_cast<float>(x) / grid_size;
    jfa_data[idx * 3 + 1] = static_cast<float>(y) / grid_size;
    jfa_data[idx * 3 + 2] = static_cast<float>(z) / grid_size;
}
