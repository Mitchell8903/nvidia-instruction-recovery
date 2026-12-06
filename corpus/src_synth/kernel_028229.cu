// task: Fused windowing, FFT, and magnitude calculation for float frames
// injection_type: safe

#include <cuda_runtime.h>

// args:   frames: pointer to input frames, complex_out: output array of complex numbers, mag_out: output array of magnitudes
// bounds: frames is a 2D array with dimensions (num_frames, frame_size), complex_out and mag_out are 1D arrays with length num_frames*frame_size
// launch: gridDim.x = ceil(num_frames / blockDim.x)

extern "C" __global__ void kernel_entry(float* frames, float* complex_out, float* mag_out) {
    const int num_frames = gridDim.x * blockDim.x;
    const int frame_size = blockIdx.y * blockDim.y + threadIdx.y;
    const int frame_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (frame_index >= num_frames || frame_size >= blockDim.y * gridDim.y) return;

    __shared__ float shared_frame[512];
    for (int i = 0; i < blockDim.x && blockIdx.x * blockDim.x + i < num_frames; ++i) {
        shared_frame[i] = frames[(blockIdx.x * blockDim.x + i) * frame_size + frame_size / 2];
    }
    __syncthreads();

    float real = 0, imag = 0;
    for (int i = 0; i < blockDim.y && blockIdx.y * blockDim.y + i < frame_size; ++i) {
        const int index = blockIdx.x * blockDim.x * frame_size + (blockIdx.y * blockDim.y + i);
        real += shared_frame[index] * cos(2 * M_PI * i / frame_size);
        imag -= shared_frame[index] * sin(2 * M_PI * i / frame_size);
    }
    __syncthreads();

    complex_out[frame_index * 2] = real;
    complex_out[frame_index * 2 + 1] = imag;

    const float magnitude = sqrt(real * real + imag * imag);
    mag_out[frame_index] = magnitude;
}
