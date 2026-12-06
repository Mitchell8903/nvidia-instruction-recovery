// task: Apply Tukey window (alpha=0.25) to float audio frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float tukey_window(float x, int n) {
    if (x < 0.0f || x > 1.0f) return 0.0f;
    if (x < 0.5f) return (1.0f - cos(2 * M_PI * x / n)) / 2.0f;
    else return 0.5f;
}

extern "C" __global__ void kernel_entry(float* input_frame, float* output_frame, int frame_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frame_size) return;

    float tukey_value = tukey_window(static_cast<float>(idx), frame_size);
    // Removed __syncthreads() here
    output_frame[idx] = input_frame[idx] * tukey_value; // Race condition introduced here
}
