// task: Compute 2D point-to-point Euclidean distance (float, batched)
// injection_type: divergent_thread

// args:   p1_x - x coordinates of points in batch 1 (char*), p1_y - y coordinates of points in batch 1 (char*), p2_x - x coordinates of points in batch 2 (char*), p2_y - y coordinates of points in batch 2 (char*), distances - output distances (float*), n_points - number of points in each batch (int)
// bounds: n_points > 0, gridDim.x * blockDim.x >= n_points
// launch: min(gridDim.x, n_points / blockDim.x) blocks

extern "C" __global__ void kernel_entry(char* p1_x, char* p1_y, char* p2_x, char* p2_y, float* distances, int n_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float dx = static_cast<float>(p1_x[idx] - p2_x[idx]);
    float dy = static_cast<float>(p1_y[idx] - p2_y[idx]);

    distances[idx] = sqrtf(dx * dx + dy * dy);

    // Injecting barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
