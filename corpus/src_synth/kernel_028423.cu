// task: Fused feature extraction (MFCC+Delta+DeltaDelta) and int8 quantization
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mfcc_input: MFCC features as float, delta_input: Delta features as float, deltaraw_input: DeltaDelta features as float, output: Quantized features as char
// bounds: mfcc_input is [num_frames, num_mfcc], delta_input is [num_frames, num_delta], deltaraw_input is [num_frames, num_deltaraw], output is [num_frames, num_features]
// launch: 1 block per frame, threads per block = min(num_features, 256)

__device__ __forceinline__ char quantize(float value) {
    int raw = static_cast<int>(value * 127.0f);
    return raw < -128 ? -128 : (raw > 127 ? 127 : static_cast<char>(raw));
}

extern "C" __global__ void kernel_entry(float* mfcc_input, float* delta_input, float* deltaraw_input, char* output) {
    const int frame = blockIdx.x;
    const int num_mfcc = 13; // Example MFCC feature count
    const int num_delta = 13; // Example Delta feature count
    const int num_deltaraw = 13; // Example DeltaDelta feature count
    const int num_features = num_mfcc + num_delta + num_deltaraw;

    if (frame >= gridDim.x) return;

    for (int i = threadIdx.x; i < num_features; i += blockDim.x) {
        float mfcc = mfcc_input[frame * num_mfcc + i];
        float delta = delta_input[frame * num_delta + i];
        float deltaraw = deltaraw_input[frame * num_deltaraw + i];

        output[frame * num_features + i] = quantize(mfcc);
        __syncthreads(); // Added syncthreads here
        output[frame * num_features + i + num_mfcc] = quantize(delta);
        output[frame * num_features + i + 2 * num_mfcc] = quantize(deltaraw);
    }
}
