// task: Ligand descriptor calculation (float, MACCS keys, bitwise)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float array of ligand fingerprints, output: char array to store MACCS keys
// bounds: input size is a multiple of blockDim.x, output size is ceil(input size / 8)
// launch: gridDim.x * blockDim.x must be at least the number of fingerprints

__device__ bool getBit(const float* fingerprint, int bitIndex) {
    int byteIndex = bitIndex / 32;
    int bitInByte = bitIndex % 32;
    return (reinterpret_cast<const unsigned int*>(fingerprint)[byteIndex] >> bitInByte) & 1;
}

__device__ void setBit(char* output, int bitIndex) {
    int byteIndex = bitIndex / 8;
    int bitInByte = bitIndex % 8;
    output[byteIndex] |= (1 << bitInByte);
}

extern "C" __global__ void kernel_entry(float* input, char* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    for (int bit = 0; bit < 167; ++bit) { // 167 is the number of MACCS keys
        bool maccsBit = true;
        for (int fingerprintIndex = 0; fingerprintIndex < size; ++fingerprintIndex) {
            if (getBit(&input[fingerprintIndex], bit)) {
                maccsBit &= getBit(&input[fingerprintIndex], fingerprintIndex);
            }
        }
        setBit(output, bit); // Moved __syncthreads() here
    }
}
