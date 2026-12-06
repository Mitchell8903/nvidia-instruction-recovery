// task: Generate a list of all identified PTMs and their locations (int, float, char, atomic add)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: Pointer to input data, n: Number of elements, ptm_list: Pointer to store PTM locations, threshold: Threshold for PTM detection
// bounds: n >= 0, ptm_list has enough space to store all identified PTMs
// launch: Grid size and block size should be chosen such that the entire data array is processed
extern "C" __global__ void kernel_entry(float* data, int n, int* ptm_list, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (data[idx] > threshold) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        ptm_list[blockIdx.x * blockDim.x + threadIdx.x / 32] |= (1 << (threadIdx.x % 32));
    }
}
