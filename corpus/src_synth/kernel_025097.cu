// task: GMM-EM: Assign float points to GMM components based on maximum responsibility
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* points, int n_points, int n_components, float* responsibilities) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (point_idx >= n_points) return;

    float max_responsibility = -1.0f;
    int component_idx = -1;

    for (int i = 0; i < n_components; ++i) {
        float responsibility = responsibilities[point_idx * n_components + i];
        if (responsibility > max_responsibility) {
            max_responsibility = responsibility;
            component_idx = i;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < 128) { __syncthreads(); }  // Divergent barrier

    // Assign the point to the maximum responsibility component
    atomicAdd((int*)&responsibilities[point_idx * n_components + component_idx], 1);
}
