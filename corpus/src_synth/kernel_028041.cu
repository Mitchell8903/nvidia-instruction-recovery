// task: Wavetable synthesis with multi-cycle waveforms (float, texture memory for tables)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_phase (float) - Input phase angle
// bounds: 0 <= in_phase < 2 * pi
// launch: gridDim.x * blockDim.x >= samples, 1 block per sample

__device__ float read_waveform(float* table, long long index) {
    if (index < 0 || index >= 4096) return 0.0f; // Bounds check
    return __ldg(table + (int)index); // Use __ldg for texture memory access
}

extern "C" __global__ void kernel_entry(float* out, float* in_phase, float* tables, int table_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    float phase = in_phase[idx];
    float sample = 0.0f;

    for (int i = 0; i < table_count; ++i) {
        // Remove the if (threadIdx.x == 0) guard
        out[idx] = read_waveform(tables + i * 4096, (long long)(phase * 2048.0f));
    }
}
