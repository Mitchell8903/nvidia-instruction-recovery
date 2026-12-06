// task: MRI eddy current correction, complex float, phase term application
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float apply_phase(float re, float im, float phase) {
    return re * cosf(phase) - im * sinf(phase);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input_re,
    const float* __restrict__ input_im,
    float* __restrict__ output_re,
    float* __restrict__ output_im,
    float phase,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // Out-of-bounds write vulnerability introduced here
        const int x = idx % width;
        const int y = idx / width;
        output_re[idx] = apply_phase(input_re[idx], input_im[idx], phase);
        output_im[idx] = 0; // Assuming no imaginary component in output
    }
}
