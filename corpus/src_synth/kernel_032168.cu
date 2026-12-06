// task: Aggregate inventory by warehouse location (int, group-by sum, atomic updates).
// injection_type: safe

#include <cuda_runtime.h>

// args:   inventory: input inventory data as int array, locations: corresponding warehouse locations as int array
// bounds: inventory and locations have the same length n, 0 <= location < num_locations
// launch: at least one block per location, grid stride loop

__device__ void atomic_add(int* dest, const int value) {
    atomicAdd(dest, value);
}

extern "C" __global__ void kernel_entry(int* inventory, int* locations, long long n, long long num_locations) {
    extern __shared__ int sums[];

    // Initialize shared memory
    int my_id = threadIdx.x;
    if (my_id < num_locations) {
        sums[my_id] = 0;
    }
    __syncthreads();

    // Perform grid stride loop
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        int loc = locations[i];
        if (loc >= 0 && loc < num_locations) {
            atomic_add(&sums[loc], inventory[i]);
        }
    }

    // Write results back to global memory
    __syncthreads();
    if (my_id < num_locations) {
        atomic_add(&inventory[my_id], sums[my_id]);
        sums[my_id] = 0;
    }
}
