// task: Convert temperature from Kelvin to Celsius in-place for a 3D grid (float).
// injection_type: war_data_race

// args:   d_temp: input/output array of temperatures in Kelvin, dimx: width, dimy: height, dimz: depth
// bounds: gridDim.x * blockDim.x >= dimx, gridDim.y * blockDim.y >= dimy, gridDim.z * blockDim.z >= dimz
// launch: 1D_launch_config([dimx * dimy * dimz], [block_size_x * block_size_y * block_size_z])

extern "C" __global__ void kernel_entry(float* d_temp, int dimx, int dimy, int dimz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(dimx * dimy * dimz)) {
        // Convert Kelvin to Celsius
        float temp = d_temp[idx];
        __syncthreads(); // Missing synchronization barrier
        d_temp[idx] -= 273.15f;
    }
}
