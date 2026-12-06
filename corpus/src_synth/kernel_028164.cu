// task: Apply periodic Hamming window to half audio frame
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int frame_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frame_size / 2) return;

    float window_value = sinf(M_PI * idx / (frame_size / 2 - 1));
    // Removed __syncthreads()
    output[idx] = static_cast<char>(input[idx] * window_value);
}
