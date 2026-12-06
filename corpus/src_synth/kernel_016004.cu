// task: Apply 2D first-order upwind advection on a global grid with L2 cache hints (float).
// injection_type: oob_write

// args:   float* u_in - input field to advect, float* u_out - output field, const int width - grid width, const int height - grid height, const float dt - time step, const float dx - spatial step in x direction, const float dy - spatial step in y direction, const int advection_dir_x - direction of advection in x (1 or -1), const int advection_dir_y - direction of advection in y (1 or -1)
// bounds: width > 0, height > 0
// launch: blockIdx.x < (width + 2) / blockDim.x, blockIdx.y < (height + 2) / blockDim.y

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, const int width, const int height, const float dt, const float dx, const float dy, const int advection_dir_x, const int advection_dir_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float s_u[16][16];

    if (x < width && y < height) {
        s_u[threadIdx.y][threadIdx.x] = u_in[y * width + x];
    } else {
        s_u[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    float u_out_val = 0.0f;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        int upwind_x = x + advection_dir_x * 2;
        int upwind_y = y + advection_dir_y * 2;

        if (upwind_x >= 0 && upwind_x < width && upwind_y >= 0 && upwind_y < height) {
            u_out_val = s_u[threadIdx.y + advection_dir_y][threadIdx.x + advection_dir_x];
        } else {
            u_out_val = s_u[threadIdx.y][threadIdx.x];
        }
    }

    if (x < width && y < height) {
        u_out[y * width + x] = s_u[threadIdx.y][threadIdx.x] - dt * (u_out_val - s_u[threadIdx.y][threadIdx.x]) / dx; // OOB write here: s_u[threadIdx.y][threadIdx.x] is written twice
    }
}
