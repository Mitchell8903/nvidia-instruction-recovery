// task: Update bin contents after picks/puts (int, atomic CAS for inventory, in-place).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   idx - item index, pick_count - number of items picked, put_count - number of items put, inventory - pointer to inventory array
// bounds: 0 <= idx < inventory size, 0 <= pick_count, put_count <= inventory[idx]
// launch: grid-stride loop over all items in inventory

extern "C" __global__ void kernel_entry(int* idx, int* pick_count, int* put_count, int* inventory) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= *idx) return;

    atomicCAS(&inventory[global_idx], pick_count[global_idx], pick_count[global_idx] - 1);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (put_count[global_idx] > 0) {
        inventory[global_idx]++;
    }
}
