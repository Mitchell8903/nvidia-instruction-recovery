// task: Sample playback (float, pitch control via linear interpolation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input audio samples [in], dst: output audio samples [out], pitch_factor: pitch control factor [in]
// bounds: 0 <= i < gridDim.x * blockDim.x, 0 <= j < blockDim.y
// launch: (gridDim.x * blockDim.x) samples in, (blockDim.y) samples out

__device__ float interpolate(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, float pitch_factor, int src_len) {
    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int output_index = blockIdx.y;

    if (output_index >= blockDim.y) return; // Early return for out-of-bounds block

    int input_index = static_cast<int>(global_id * pitch_factor);
    if (input_index < 0 || input_index >= src_len - 1) {
        dst[output_index] = 0.0f; // Bounds check and zero-padding
        return;
    }

    float t = global_id * pitch_factor - input_index;
    dst[output_index] = interpolate(src[input_index], src[input_index + 1], t);

    __syncthreads(); // Ensure all reads are done before any writes
}
