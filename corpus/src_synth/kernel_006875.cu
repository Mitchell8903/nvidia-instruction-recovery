// task: Compute bond angle forces (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions: float* - input array of atom positions, size Nx3
// bounds: N >= 1 (number of atoms)
// launch: grid size should be (N/128 + 1), block size should be (128)

extern "C" __global__ void kernel_entry(float* positions) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (index <= N) {  // Out-of-bounds write vulnerability
        positions[index] += 1.0f;  // Writing one past the allocated range
    }
}
