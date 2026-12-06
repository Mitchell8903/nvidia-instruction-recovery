// task: Store nearest 2D site ID and distance for a region using float Euclidean distance with bounding box culling.
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(int id, float x, float y, float bounds_min_x, float bounds_max_x, float bounds_min_y, float bounds_max_y, int* site_ids, float* site_xs, float* site_ys, int num_sites) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (bounds_max_x - bounds_min_x + 1) * (bounds_max_y - bounds_min_y + 1)) return;

    const int ix = idx % ((int)(bounds_max_x - bounds_min_x + 1)) + (int)bounds_min_x;
    const int iy = idx / ((int)(bounds_max_x - bounds_min_x + 1)) + (int)bounds_min_y;

    float min_distance = __FLT_MAX__;
    int nearest_site_id = -1;

    for (int i = 0; i < num_sites; ++i) {
        const float dx = ix - site_xs[i];
        const float dy = iy - site_ys[i];
        if (dx * dx + dy * dy < min_distance) {
            min_distance = dx * dx + dy * dy;
            nearest_site_id = site_ids[i];
        }
    }

    // Store result in global memory
    extern __shared__ char shared_storage[];
    int* shared_site_ids = reinterpret_cast<int*>(shared_storage);
    float* shared_distances = reinterpret_cast<float*>(shared_storage + num_sites * sizeof(int));

    shared_site_ids[threadIdx.x] = nearest_site_id;
    shared_distances[threadIdx.x] = min_distance;

    __syncthreads();

    if (threadIdx.x < 32) {
        int global_idx = id * blockDim.x;
        for (int i = 0; i < blockDim.x; ++i) {
            if (global_idx + i >= num_sites) break;
            site_ids[global_idx + i] = shared_site_ids[i];
            site_xs[global_idx + i] = ix;
            site_ys[global_idx + i] = iy;
        }
    }
}
