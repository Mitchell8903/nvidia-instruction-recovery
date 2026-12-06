// task: Perform a localized reduction of kinetic energy within a cell block using warp shuffle (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input array containing float values representing kinetic energies
// bounds: 0 <= idx < num_elements, where num_elements is a power of two
// launch: block size must be 32 (1 warp), grid size must be (num_elements + 31) / 32

__device__ float shuffle_reduce(float data, int stride) {
    for (int s = stride / 2; s > 0; s >>= 1) {
        float neighbor = __shfl_down_sync(0xFFFFFFFF, data, s);
        if (threadIdx.x < s) data += neighbor;
    }
    return data;
}

extern "C" __global__ void kernel_entry(float* data, int num_elements) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    // Remove bounds check
    float kinetic_energy = shuffle_reduce(data[idx], blockDim.x);
    if (threadIdx.x == 0) {
        // Shift write index by +1
        data[blockIdx.x + 1] = kinetic_energy; // OOB WRITE
    }
}
