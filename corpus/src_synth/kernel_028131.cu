// task: Batched pre-emphasis for float frames using shared memory for input
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_frames: input audio frames (float), out_frames: output audio frames (float), alpha: emphasis coefficient (float), num_frames: number of frames in the batch (int)
// bounds: in_frames and out_frames must have at least num_frames * frame_length elements
// launch: gridDim.x should be equal to the number of blocks, blockDim.x should be equal to the length of each audio frame

__device__ float pre_emphasis(float prev, float curr, float alpha) {
    return alpha * prev + curr;
}

extern "C" __global__ void kernel_entry(float* in_frames, float* out_frames, float alpha, int num_frames) {
    const int frame_length = blockDim.x;
    const int idx = blockIdx.x * frame_length + threadIdx.x;

    if (idx >= num_frames * frame_length) return;

    extern __shared__ float shared_frame[];

    // Load data into shared memory
    int global_idx = blockIdx.x * frame_length * 2 + threadIdx.x;
    shared_frame[threadIdx.x] = (global_idx < num_frames * frame_length) ? in_frames[global_idx / 2] : 0.0f;
    __syncthreads();

    if (threadIdx.x > 0) {
        out_frames[idx] = pre_emphasis(shared_frame[threadIdx.x - 1], shared_frame[threadIdx.x], alpha);
    }

    // Handle edge case for the first element
    if (idx == 0) {
        out_frames[0] = in_frames[0];
    }
}
