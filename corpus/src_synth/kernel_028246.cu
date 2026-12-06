// task: Batched calculation of log-power spectrum for half frames
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    if (x > 0.0f) return log(x);
    return -1e30f; // Return a large negative number for invalid input
}

extern "C" __global__ void kernel_entry(char* output, char* input, int batch_size, int half_frame_length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * half_frame_length)) return;

    const int frame_idx = idx / half_frame_length;
    const int half_frame_idx = idx % half_frame_length;
    float sum = 0.0f;

    for (int i = 0; i < half_frame_length; ++i) {
        float value = input[frame_idx * half_frame_length + i] * 0.125f;
        sum += safe_log(value);
        output[idx] = static_cast<char>(sum); // Removed __syncthreads() here
    }
}
