// task: Apply Hamming window to float frame with shared memory staging
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_frame (float*): Input audio frame
// bounds: input_frame is a valid pointer; length is positive
// launch: gridDim.x * blockDim.x >= length, where length is the frame size

__device__ float hamming_window(int index, int length) {
    return 0.54f - 0.46f * cos(2 * M_PI * index / (length - 1));
}

extern "C" __global__ void kernel_entry(float* input_frame, float* output_frame, int length) {
    extern __shared__ float shared_frame[];

    int global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index < length) {
        shared_frame[threadIdx.x] = input_frame[global_index];
    }

    __syncthreads();

    if (threadIdx.x < length / 2) { // Introduce divergence
        output_frame[global_index] = shared_frame[threadIdx.x] * hamming_window(threadIdx.x, length);
    }
}
