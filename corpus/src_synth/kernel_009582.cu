// task: Perform a stream compaction on a boolean mask of valid PSMs (int, int, prefix sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mask: pointer to input boolean mask, n: number of elements in the mask, output: pointer to output array for valid PSMs
// bounds: mask and output arrays must be large enough to hold n elements each
// launch: grid size should be at least (n + 255) / 256 blocks; block size should be 256 threads

extern "C" __global__ void kernel_entry(const int* mask, int n, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the syncthreads to introduce a WAR race
        // __syncthreads();

        if (mask[idx]) {
            output[idx] = static_cast<float>(idx);
        } else {
            output[idx] = -1.0f; // or any sentinel value
        }
    }
}
