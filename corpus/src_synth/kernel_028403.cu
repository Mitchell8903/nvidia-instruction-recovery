// task: Compute short-term energy for float audio frame
// injection_type: oob_read

#include <cuda_runtime.h>

#define FRAME_SIZE 1024

__device__ float compute_energy(float* frame, int start_index, int end_index) {
    float energy = 0.0f;
    for (int i = start_index; i <= end_index; ++i) { // Out-of-bounds read here
        float sample = frame[i + 1]; // Shifted by +1
        energy += sample * sample;
    }
    return energy;
}

extern "C" __global__ void kernel_entry(float* audio_frame, float* energies, int num_frames) {
    int frame_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame_id < num_frames) {
        int start_index = frame_id * FRAME_SIZE;
        int end_index = start_index + FRAME_SIZE - 1;
        energies[frame_id] = compute_energy(audio_frame, start_index, end_index);
    }
}
