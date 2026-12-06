// task: Manage per-block ray queue in shared memory (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rays[] - input ray queue, rays_out[] - output ray queue, queue_size - size of the ray queue, block_id - unique block ID for each thread block
// bounds: rays and rays_out must be allocated with at least queue_size elements. queue_size must be a multiple of blockDim.x.
// launch: gridDim.x * blockDim.x must equal or exceed queue_size.

extern "C" __global__ void kernel_entry(int* rays, int* rays_out, int queue_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(queue_size)) return;

    // Simulate processing each ray
    int processed_ray = rays[idx] * 2; // Example operation: multiply by 2

    __syncthreads(); // Move this line to before the write

    // Write the processed ray back to the output queue
    rays_out[idx] = processed_ray;
}
