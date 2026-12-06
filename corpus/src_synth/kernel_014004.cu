// task: Complex float 1D Phased Array Antenna Steering Vector generation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_phase_shifts: char* - pointer to phase shifts array (float32)
// bounds: input_phase_shifts is valid for [0, width)
// launch: dynamic launch with varying grid and block sizes

__device__ float calculate_steering_vector(float phase_shift) {
    return sin(phase_shift);
}

extern "C" __global__ void kernel_entry(const char* input_phase_shifts, float* output_steering_vector, int width) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(width)) {
        return;
    }

    const float phase_shift = *reinterpret_cast<const float*>(input_phase_shifts + index * sizeof(float));
    if (threadIdx.x < width / 2) {  // Injected divergence
        __syncthreads();
    }
    output_steering_vector[index] = calculate_steering_vector(phase_shift);
}
