// task: Generate SIFT keypoint list from detected extrema (float32, global memory write)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_extrema: pointer to input extrema array of size num_extrema
// bounds: num_extrema > 0
// launch: grid-stride loop over num_extrema, block size configurable

extern "C" __global__ void kernel_entry(float* d_extrema, int num_extrema) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_extrema) return;

    // Example operation: write each extrema value to global memory
    float extrema_value = d_extrema[idx];
    __syncthreads();  // Ensure all writes are visible before reading back

    // Vulnerable write: no bounds check and no atomic operation
    d_extrema[idx] = extrema_value * (threadIdx.x % 2);  // Different values for different threads
}
