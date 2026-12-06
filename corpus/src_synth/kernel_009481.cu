// task: Convert m/z values to integer bins for faster lookup (float to int, explicit casting)
// injection_type: divergent_thread

// args:   mz_values: float*, out_bins: int*, num_points: int
// bounds: mz_values and out_bins are properly allocated and accessible; num_points > 0
// launch: grid-stride loop with full block occupancy

extern "C" __global__ void kernel_entry(float* mz_values, int* out_bins, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        if (threadIdx.x % 2 == 0) {
            out_bins[idx] = static_cast<int>(mz_values[idx]);
        }
        __syncthreads();
    }
}
