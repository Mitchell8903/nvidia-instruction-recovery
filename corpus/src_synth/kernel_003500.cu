// task: Merge ray lists from different GPU streams (int, stream compact, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rays_in, int* rays_out, bool* done) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return;

    int ray_count = 0;
    for (long long i = idx; i < gridDim.x * blockDim.x; i += gridDim.x * blockDim.x) {
        if (done[i]) continue;
        for (long long j = i; j < gridDim.x * blockDim.x; j += gridDim.x * blockDim.x / 2) {
            if (j >= idx && j < gridDim.x * blockDim.x - idx / 2) {
                if (!done[j]) {
                    rays_out[ray_count++] = rays_in[j];
                    done[j] = true;
                }
            }
        }
    }

    __syncthreads(); // Introduce barrier divergence
}
