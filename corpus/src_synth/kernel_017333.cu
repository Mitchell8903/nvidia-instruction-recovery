// task: Generate unique IDs using an atomic counter (atomic add int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   id_counter - pointer to global atomic integer for ID generation
// bounds: none, should be initialized before kernel launch
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(int* id_counter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) { // Example bound, adjust as needed
        int current_id;
        do {
            current_id = atomicAdd(id_counter, 1);
        } while (current_id >= 1024); // Example bound, adjust as needed

        if (threadIdx.x % 2 == 0) { // Inject barrier divergence here
            __syncthreads();
        }
    }
}
