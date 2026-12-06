// task: Batched real-to-complex FFT and complex conjugation for half frames
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to batched real data (float), output: Pointer to batched complex data (complex float), n_frames: Number of frames in the batch, frame_size: Size of each frame
// bounds: 0 <= i < n_frames, 0 <= j < frame_size / 2
// launch: N/A (assumed handled externally)

__device__ void complex_conjugate(float *output, long long index) {
    output[index + 1] = -output[index + 1];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int n_frames, int frame_size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_frames * frame_size / 2) return;

    const long long index = tid * 2;
    output[index] = input[tid];
    complex_conjugate(output, index);
}
