// task: Compute 2D horizontal advection of specific humidity using Lax-Wendroff scheme (float).
// injection_type: divergent_thread

// args:   q_in [input specific humidity array], h [grid spacing], dt [time step]
// bounds: q_in is 2D grid of size (nx, ny), h > 0, dt >= 0
// launch: 1D block, 1D grid

extern "C" __global__ void kernel_entry(float* q_out, const float* q_in, float h, float dt) {
    int nx = blockDim.x * gridDim.x;
    int ny = blockDim.y * gridDim.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny) {
        float q_l = q_in[y * nx + max(0, x - 1)];
        float q_r = q_in[y * nx + min(nx - 1, x + 1)];
        float q_c = q_in[y * nx + x];

        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }

        float a1 = (q_r - q_l) / (2.0f * h);
        float a2 = (q_r - 2.0f * q_c + q_l) / (h * h);

        q_out[y * nx + x] = q_c + dt * a1 - dt * dt * a2;
    }
}
