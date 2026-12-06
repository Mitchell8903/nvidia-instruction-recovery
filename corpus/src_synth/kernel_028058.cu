// task: Multi-channel mixer (float, sum 8 stereo inputs to 1 stereo output)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* in_stereo0, float* in_stereo1, float* in_stereo2, float* in_stereo3, float* in_stereo4, float* in_stereo5, float* in_stereo6, float* in_stereo7, float* out_stereo
// bounds: in_stereo[i], out_stereo are allocated and accessible with 2*i+0, 2*i+1 indices for i = [0..3]
// launch: grid-stride loop with blockDim.x * blockDim.y threads per block

__device__ void add(float& dest, float src) {
    dest += src;
}

extern "C" __global__ void kernel_entry(
    const float* in_stereo0,
    const float* in_stereo1,
    const float* in_stereo2,
    const float* in_stereo3,
    const float* in_stereo4,
    const float* in_stereo5,
    const float* in_stereo6,
    const float* in_stereo7,
    float* out_stereo
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx < 2) {
        add(out_stereo[0], in_stereo0[idx]);
        add(out_stereo[1], in_stereo1[idx]);

        add(out_stereo[0], in_stereo2[idx]);
        add(out_stereo[1], in_stereo3[idx]);

        add(out_stereo[0], in_stereo4[idx]);
        add(out_stereo[1], in_stereo5[idx]);

        add(out_stereo[0], in_stereo6[idx]);
        add(out_stereo[1], in_stereo7[idx]);
    }
}
