// task: Fused pre-emphasis and Hamming window for float audio frame
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame: float* - input audio frame
//         output_frame: float* - output audio frame
// bounds: input_frame size is a multiple of blockDim.x * gridDim.x, output_frame has the same size
// launch: input_frame and output_frame must be allocated on device and have size that is a multiple of blockDim.x * gridDim.x

__device__ __forceinline__
float hamming_window(int index, int frame_size) {
    return 0.54 - 0.46 * cosf(2 * M_PI * index / (frame_size - 1));
}

extern "C" __global__ void kernel_entry(float* input_frame, float* output_frame, int frame_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frame_size) return;

    // Apply pre-emphasis
    float pre_emphasis = 0.97f * input_frame[idx];  // OOB READ HERE: accessing input_frame[idx - 1] when idx == 0
    output_frame[idx] = input_frame[idx] - pre_emphasis;

    // Apply Hamming window
    output_frame[idx] *= hamming_window(idx, frame_size);
}
