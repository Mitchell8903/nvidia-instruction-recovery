// task: Update density with a 2nd order explicit scheme (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   density_in: input density array, float pointer
// bounds: global size must be at least (1, 1)
// launch: grid stride loop with no shared memory, bounds checked

__device__ void update_density(float& density, const float& rho_old) {
    density = rho_old * 0.98f; // Example update rule
}

extern "C" __global__ void kernel_entry(const float* density_in, float* density_out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= width && idy < height) { // Introduce out-of-bounds write
        int global_idx = idy * width + idx;
        update_density(density_out[global_idx], density_in[global_idx]);
    }
}
