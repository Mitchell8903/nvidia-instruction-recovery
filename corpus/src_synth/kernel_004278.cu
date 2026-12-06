// task: Graph merging: node ID remapping (int new_id)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   old_id - input node ID to be remapped (int)
// bounds: none, positive old_id values assumed
// launch: 1 block with all threads

extern "C" __global__ void kernel_entry(int* new_id) {
    *new_id = gridDim.x * blockDim.x; // Vulnerable line
}
