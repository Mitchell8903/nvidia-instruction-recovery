// task: CEM compute phase shift of EM wave (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_waveform(float*): pointer to the input EM waveform
// bounds: input_size(int): size of the input waveform, positive integer
// launch: grid-stride loop over the waveform

__device__ float compute_phase_shift(float wave_val) {
    // Example phase shift calculation, replace with actual formula
    return sin(wave_val);
}

extern "C" __global__ void kernel_entry(float* input_waveform, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(input_size)) {
        return; // Bounds check
    }

    // Compute phase shift for the current element
    float phase_shift = compute_phase_shift(input_waveform[idx]);
    input_waveform[idx] = phase_shift; // Store result back to waveform

    // Race condition introduced here: missing __syncthreads()
}
