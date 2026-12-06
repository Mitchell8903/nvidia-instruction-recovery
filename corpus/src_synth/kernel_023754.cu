// task: 2D Multigrid post-smoothing step with 2 Red-Black iterations (float)
// injection_type: oob_write

// args:   float *u - input/output array, int width - grid width, int height - grid height
// bounds: width > 0, height > 0
// launch: threads per block = 16x16

extern "C" __global__ void kernel_entry(float *u, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float u_shared[17][17];
    int idx = y * width + x;

    // Load into shared memory
    u_shared[threadIdx.y + 1][threadIdx.x + 1] = u[idx];

    __syncthreads();

    // Red-Black iterations
    if ((x + y) % 2 == 0) {
        u[idx] = (u_shared[threadIdx.y - 1][threadIdx.x + 1] +
                  u_shared[threadIdx.y + 1][threadIdx.x + 1] +
                  u_shared[threadIdx.y + 1][threadIdx.x - 1] +
                  u_shared[threadIdx.y + 1][threadIdx.x + 2]) / 4.0f;
    } else {
        u[idx] = (u_shared[threadIdx.y + 1][threadIdx.x - 1] +
                  u_shared[threadIdx.y + 1][threadIdx.x + 1] +
                  u_shared[threadIdx.y - 1][threadIdx.x + 1] +
                  u_shared[threadIdx.y + 2][threadIdx.x + 1]) / 4.0f;
    }

    __syncthreads();
}
