// task: Update float bat positions with texture memory for global best access
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bat_pos[2]: output array to store updated positions, tex_id: texture ID
// bounds: bat_pos has at least gridDim.x * blockDim.x elements
// launch: 1D block, 1D grid

extern "C" __global__ void kernel_entry(float* bat_pos, int tex_id) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float new_x = tex2D<float>(tex_id, idx, 0);
    float new_y = tex2D<float>(tex_id, idx, 1);

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    bat_pos[idx] = new_x;
    bat_pos[blockDim.x * gridDim.x + idx] = new_y;
}
