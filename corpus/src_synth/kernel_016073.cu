// task: Calculate 3D pressure-gradient force in terrain-following coordinates (double).
// injection_type: divergent_thread

// args:   float* d_pressure, float* d_velocity, float* d_height, int width, int height, int depth
// bounds: width > 0, height > 0, depth > 0
// launch: (gridDim.x * blockDim.x) >= width, (gridDim.y * blockDim.y) >= height, (gridDim.z * blockDim.z) >= depth

extern "C" __global__ void kernel_entry(float* d_pressure, float* d_velocity, float* d_height, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    double pressure = d_pressure[z * width * height + y * width + x];
    double velocity_x = d_velocity[(z + 1) * width * height + y * width + x] - d_velocity[z * width * height + y * width + x];
    double velocity_y = d_velocity[z * width * height + (y + 1) * width + x] - d_velocity[z * width * height + y * width + x];
    double velocity_z = d_velocity[(z + 1) * width * height + y * width + x] - d_velocity[z * width * height + y * width + x];

    double dx = x;
    double dy = y;
    double dz = z;

    if (threadIdx.x < width / 2) {
        double pressure_gradient_x = (pressure - d_pressure[(z + 1) * width * height + y * width + x]) / dx;
        d_velocity[z * width * height + y * width + x] += pressure_gradient_x * velocity_x;
    }

    __syncthreads();

    double pressure_gradient_y = (pressure - d_pressure[z * width * height + (y + 1) * width + x]) / dy;
    double pressure_gradient_z = (pressure - d_pressure[z * width * height + y * width + x]) / dz;

    d_velocity[z * width * height + y * width + x] += pressure_gradient_y * velocity_y + pressure_gradient_z * velocity_z;
}
