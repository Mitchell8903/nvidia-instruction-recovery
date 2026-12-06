// task: Generate grid for a heightfield fluid simulation (float width, height, int x_res, y_res, float height_value)
// injection_type: divergent_thread

// args:   width - total width of the heightfield, height - total height of the heightfield, x_res - number of grid points in x direction, y_res - number of grid points in y direction, height_value - initial height value for each point
// bounds: width > 0, height > 0, x_res > 1, y_res > 1
// launch: gridDim.x * blockDim.x >= x_res, gridDim.y * blockDim.y >= y_res

extern "C" __global__ void kernel_entry(float* heights, float width, float height, int x_res, int y_res, float height_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < x_res && idy < y_res) {
        long long linear_idx = static_cast<long long>(idy) * x_res + idx;
        heights[linear_idx] = height_value;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread barrier
    }
}
