// task: Compute a hash for a 3D integer coordinate (int3 coord, uint hash_output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coord - input 3D integer coordinate
// bounds: none
// launch: grid-stride loop

__device__ unsigned int hash_int(int x) {
    return (x * 2654435769U);
}

extern "C" __global__ void kernel_entry(const int* coord, unsigned int* hash_output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        const int x = coord[0];
        const int y = coord[1];
        const int z = coord[2];
        unsigned int h = hash_int(x) ^ hash_int(y) ^ hash_int(z);
        hash_output[1] = h; // Out-of-bounds write here
    }
}
