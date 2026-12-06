// task: General: Copy half array to float array (precision conversion)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size / 2) return;

    // Convert char to float and store in output array
    output[idx] = static_cast<float>(input[idx]); // Removed __syncthreads()
}
