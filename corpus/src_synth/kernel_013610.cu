// task: MRI k-space to image domain (NUFFT adjoint), complex float, with precomputed gridding kernels
// injection_type: raw_data_race

// args:   in: input data in complex float format, out: output data in complex float format, kernel: precomputed gridding kernel, grid_size: size of the grid, kernel_size: size of the kernel, num_points: number of points to process
// bounds: grid_size[0] > 0, grid_size[1] > 0, kernel_size > 0, num_points > 0
// launch: (grid_size.x * grid_size.y) threads per block

extern "C" __global__ void kernel_entry(float2* in, float2* out, const float* kernel, int grid_size[2], int kernel_size, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    long long x = idx % grid_size[0];
    long long y = idx / grid_size[0];

    float2 sum = make_float2(0.0f, 0.0f);
    for (int k = -kernel_size / 2; k <= kernel_size / 2; ++k) {
        int kernel_idx = (y + k) * grid_size[0] + x;
        if (kernel_idx >= 0 && kernel_idx < grid_size[0] * grid_size[1]) {
            sum.x += in[idx].x * kernel[kernel_idx];
            sum.y += in[idx].y * kernel[kernel_idx];
        }
    }

    out[idx].x = sum.x; // Race condition here
    __syncthreads(); // Moved sync barrier to after read
    out[idx].y = sum.y;
}
