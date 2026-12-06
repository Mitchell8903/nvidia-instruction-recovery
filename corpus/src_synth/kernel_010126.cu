// task: Calculate maximum drawdown (float) for each simulated portfolio path.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float max_drawdown(float *path, int length) {
    if (length <= 1) return 0.0f;
    
    float max_so_far = path[0];
    float drawdown = 0.0f;
    
    for (int i = 1; i < length; ++i) {
        if (path[i] > max_so_far) {
            max_so_far = path[i];
        } else {
            float current_drawdown = (max_so_far - path[i]) / max_so_far;
            if (current_drawdown > drawdown) {
                drawdown = current_drawdown;
            }
        }
    }
    
    return drawdown;
}

extern "C" __global__ void kernel_entry(float *paths, float *drawdowns, int num_paths, int path_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) return;
    
    float *path = &paths[idx * path_length];
    drawdowns[idx] = max_drawdown(path, path_length);
}
