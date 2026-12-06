// task: Apply 2D depth-variant time-shift to a seismic section, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input seismic data [ntraces][nsamples], float*
//         output: output seismic data [ntraces][nsamples], float*
//         delays: time delays for each trace, int* (length ntraces)
// bounds: ntraces > 0, nsamples > 0
// launch: gridDim.x * blockDim.x >= ntraces, gridDim.y * blockDim.y == nsamples

__device__ float clamp(float value, float minVal, float maxVal) {
    return (value < minVal) ? minVal : ((value > maxVal) ? maxVal : value);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    const int* delays,
    int ntraces,
    int nsamples
) {
    int trace = blockIdx.x * blockDim.x + threadIdx.x;
    if (trace >= ntraces) return;

    for (int sample = 0; sample <= nsamples; ++sample) { // Out-of-bounds read here
        int delay = delays[trace];
        int srcSample = clamp(sample - delay, 0, nsamples - 1);
        output[trace * nsamples + sample] = input[trace * nsamples + srcSample];
    }
}
