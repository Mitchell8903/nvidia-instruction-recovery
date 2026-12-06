// task: Embed watermark into Mel-frequency cepstral coefficients (MFCCs) for audio `float` data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to MFCCs, float* [in]
//         watermark: pointer to watermark data, char* [in]
//         output_data: pointer to output MFCCs with embedded watermark, float* [out]
//         num_frames: number of frames in the MFCCs, int [in]
//         watermark_size: size of the watermark in bytes, int [in]
// bounds: input_data and output_data must point to valid memory
// launch: gridDim.x * blockDim.x >= num_frames + watermark_size

__device__ float embed_watermark_in_mfcc(float mfcc, char watermark_bit) {
    unsigned int int_part = *reinterpret_cast<unsigned int*>(&mfcc);
    unsigned int frac_part = (int_part & 0x7FFFFF) | 0x400000;
    unsigned int water_int = *reinterpret_cast<unsigned int*>(watermark_bit);
    int bit_to_set = __ffs(water_int) - 1;
    if (bit_to_set >= 23) return mfcc; // Skip special cases
    frac_part |= (1 << bit_to_set);
    return *reinterpret_cast<float*>(&frac_part);
}

extern "C" __global__ void kernel_entry(float* input_data, const char* watermark, float* output_data, int num_frames, int watermark_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_frames) return;

    // Embed the watermark
    char watermark_bit = watermark[idx % watermark_size];
    output_data[idx] = embed_watermark_in_mfcc(input_data[idx], watermark_bit);
}
