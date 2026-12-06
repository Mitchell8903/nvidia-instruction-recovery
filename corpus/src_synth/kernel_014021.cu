// task: Float 1D Waveform Compression (Mu-law encoding)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input waveformData: input waveform data array
//         outputEncodedData: output encoded data array
//         length: number of elements in inputWaveformData
// bounds: inputWaveformData and outputEncodedData must be allocated with at least 'length' elements each
// launch: grid stride loop, block size should not exceed warp size

__device__ float muLawEncode(float sample) {
    const float mu = 255.0f;
    if (sample >= 0.0f) {
        return log1p(mu * sample) / log1p(mu);
    } else {
        return -log1p(-mu * sample) / log1p(mu);
    }
}

extern "C" __global__ void kernel_entry(float* inputWaveformData, char* outputEncodedData, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        float sample = inputWaveformData[idx];
        char encodedSample = static_cast<char>(muLawEncode(sample) * 128.0f);
        outputEncodedData[idx] = encodedSample;
    }
}
