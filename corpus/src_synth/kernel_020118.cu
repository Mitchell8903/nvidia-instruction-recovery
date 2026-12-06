// task: Update lattice sites for KMC based on selected event (int, atomic CAS)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   selected_event: int, index of the event to process
// bounds: grid size must be at least 1x1, block size must be at least 1x1
// launch: dynamically allocated memory is not allowed

__device__ void update_lattice_site(int* lattice, int idx) {
    if (idx >= 0 && idx < sizeof(lattice)) {
        atomicCAS(&lattice[idx], lattice[idx], lattice[idx] + 1);
    }
}

extern "C" __global__ void kernel_entry(int* lattice, int selected_event) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx % 2 == 0) {
        __syncthreads();
    }
    update_lattice_site(lattice, idx);
}
