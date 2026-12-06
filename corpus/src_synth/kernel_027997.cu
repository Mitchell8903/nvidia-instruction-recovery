// task: Sidechain compressor (float, gain reduction based on a different input's RMS)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_rms: input signal RMS values, out_gain: output gain reduction, sidechain_in: sidechain input signal
// bounds: in_rms has size N, out_gain and sidechain_in have size M, where M <= N
// launch: grid size (1, 1), block size (N, 1)

__device__ float rms_to_gain(float rms) {
    return rms > 0.0f ? 1.0f / rms : 1.0f;
}

extern "C" __global__ void kernel_entry(const float* in_rms, float* out_gain, const float* sidechain_in, int N, int M) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < M) {
        float sc_rms = 0.0f;
        for (int i = 0; i < N; ++i) {
            sc_rms += sidechain_in[i] * sidechain_in[i];
        }
        // Remove __syncthreads() here to introduce a RAW race
        out_gain[tid] = rms_to_gain(sc_rms);
    }
}
