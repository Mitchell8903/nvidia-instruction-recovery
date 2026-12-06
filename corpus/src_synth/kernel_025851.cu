// task: Build a 2D histogram of sampled float pairs (atomic increments).
// injection_type: safe

// args:   x_samples: float array, y_samples: float array, bin_width: float, xmin: float, ymin: float, histogram: int2 array
// bounds: grid_size.x * block_size.x * grid_size.y * block_size.y must be at least the number of samples
// launch: 1D grid and 1D block

extern "C" __global__ void kernel_entry(float* x_samples, float* y_samples, float bin_width, float xmin, float ymin, int2* histogram) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x * blockDim.y * blockIdx.y) return;

    float x = x_samples[idx];
    float y = y_samples[idx];

    // Calculate bin indices
    int bin_x = static_cast<int>((x - xmin) / bin_width);
    int bin_y = static_cast<int>((y - ymin) / bin_width);

    // Bounds check
    if (bin_x >= 0 && bin_x < histogram[0].x && bin_y >= 0 && bin_y < histogram[0].y) {
        atomicAdd(&histogram[(bin_y * histogram[0].x + bin_x)].x, 1);
        atomicAdd(&histogram[(bin_y * histogram[0].x + bin_x)].y, 1);
    }
}
