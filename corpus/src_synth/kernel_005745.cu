// task: DES S-box lookup (constant memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sbox_data: pointer to constant S-box data, idx: index into S-box
// bounds: 0 <= idx < 256
// launch: 1D grid of 256 threads, no block size restriction
extern "C" __global__ void kernel_entry(const unsigned char* sbox_data, unsigned char* output, int idx) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < 256) {
        // Removed the sync to introduce WAR data race
        output[global_idx] = sbox_data[idx];
    }
}
