// task: Apply Hamming window to float frame, writing with L2 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame - input data array of floats (read-only)
//         output_frame - output data array of floats (write-only)
//         window_size - size of the Hamming window (input size)
// bounds: input_frame and output_frame are at least window_size elements long
// launch: gridDim.x * blockDim.x >= window_size

__device__ float hamming_window(int i, int N) {
    return 0.54f - 0.46f * cos(2.0f * M_PI * i / (N - 1));
}

extern "C" __global__ void kernel_entry(float* input_frame, float* output_frame, int window_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= window_size) { // Out-of-bounds read introduced here
        output_frame[idx] = input_frame[idx] * hamming_window(idx, window_size);
    }
}
