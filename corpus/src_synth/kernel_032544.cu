// task: Virtual screening result filtering (float, thresholding, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - pointer to input array; n: int - number of elements; threshold: float - value to threshold against
// bounds: 0 <= i < n
// launch: grid-stride loop, block size should be a multiple of 32 for efficiency

extern "C" __global__ void kernel_entry(float* input, int n, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    if (input[idx] < threshold) {
        // Introduce WAR data race by removing the sync
        __syncthreads();
        input[idx] = 0.0f;
    }
}
