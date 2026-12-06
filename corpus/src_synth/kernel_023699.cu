// task: 2D FVM face flux calculation with cell-centered variables (float)
// injection_type: war_data_race

// args:   u_ptr - pointer to cell-centered variable array, dx - grid spacing in x-direction, dy - grid spacing in y-direction, nx - number of cells in x-direction, ny - number of cells in y-direction, flux_x_ptr - pointer to x-flux array, flux_y_ptr - pointer to y-flux array
// bounds: u_ptr is at least (nx+1)*(ny+1) elements, dx and dy are positive, nx and ny are positive integers
// launch: gridDim.x * blockDim.x >= nx+1, gridDim.y * blockDim.y >= ny+1

extern "C" __global__ void kernel_entry(float* u_ptr, float dx, float dy, int nx, int ny, float* flux_x_ptr, float* flux_y_ptr) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx+1 || y >= ny+1) return;

    __shared__ float u_shared[3][3];

    // Load data into shared memory
    u_shared[1][1] = u_ptr[(y-1)*(nx+2) + x];
    if (x > 0) u_shared[1][0] = u_ptr[(y-1)*(nx+2) + x-1];
    if (x < nx) u_shared[1][2] = u_ptr[(y-1)*(nx+2) + x+1];
    if (y > 0) u_shared[0][1] = u_ptr[(y-2)*(nx+2) + x];
    if (y < ny) u_shared[2][1] = u_ptr[y*(nx+2) + x];

    // Remove the synchronization barrier
    // __syncthreads();

    // Calculate x-flux and y-flux
    float flux_x = 0.5f * (u_shared[1][1] + u_shared[1][2]) * dx;
    float flux_y = 0.5f * (u_shared[1][1] + u_shared[2][1]) * dy;

    // Store the results
    if (x > 0) flux_x_ptr[(y-1)*(nx+1) + x-1] = flux_x;
    if (y > 0) flux_y_ptr[(y-1)*(nx+1) + x] = flux_y;
}
