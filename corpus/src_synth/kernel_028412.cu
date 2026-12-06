// task: Concatenate 20 MFCC, 20 Delta, 20 Delta-Delta into 60D half feature vector
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_mfcc: input MFCC features (char*), in_delta: input Delta features (char*), in_ddelta: input Delta-Delta features (char*)
// bounds: in_mfcc, in_delta, and in_ddelta must be at least 20 elements long
// launch: gridDim.x * blockDim.x >= 60

__device__ void concat_features(char* out, const char* in1, const char* in2, const char* in3) {
    for (int i = 0; i < 20; ++i) {
        out[i] = in1[i];
        out[i + 20] = in2[i];
        out[i + 40] = in3[i];
    }
}

extern "C" __global__ void kernel_entry(char* out, const char* in_mfcc, const char* in_delta, const char* in_ddelta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 60) {
        concat_features(out + idx * 60, in_mfcc + idx * 20, in_delta + idx * 20, in_ddelta + idx * 20);
    }
}
