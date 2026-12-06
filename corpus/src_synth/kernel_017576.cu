// task: Batched conversion of an array of 12 floats to N 4x4 transformation matrices (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of 12 floats, out: output array of N 4x4 matrices
// bounds: N >= 1
// launch: N blocks, 1 thread per block

extern "C" __global__ void kernel_entry(const float* in, float* out) {
    const int idx = blockIdx.x;
    if (idx < 0 || idx > gridDim.x - 1) return;

    // Read input data
    const float* in_ptr = &in[idx * 12];
    float4 row0 = make_float4(in_ptr[0], in_ptr[1], in_ptr[2], 0.0f);
    float4 row1 = make_float4(in_ptr[3], in_ptr[4], in_ptr[5], 0.0f);
    float4 row2 = make_float4(in_ptr[6], in_ptr[7], in_ptr[8], 0.0f);
    float4 row3 = make_float4(in_ptr[9], in_ptr[10], in_ptr[11], 1.0f);

    // Write output data
    out[idx * 16 + 0] = row0.x;
    out[idx * 16 + 1] = row0.y;
    out[idx * 16 + 2] = row0.z;
    out[idx * 16 + 3] = row0.w;
    out[idx * 16 + 4] = row1.x;
    out[idx * 16 + 5] = row1.y;
    out[idx * 16 + 6] = row1.z;
    out[idx * 16 + 7] = row1.w;
    out[idx * 16 + 8] = row2.x;
    out[idx * 16 + 9] = row2.y;
    out[idx * 16 + 10] = row2.z;
    out[idx * 16 + 11] = row2.w;
    out[idx * 16 + 12] = row3.x;
    out[idx * 16 + 13] = row3.y;
    out[idx * 16 + 14] = row3.z;
    out[idx * 16 + 15] = row3.w;
}
