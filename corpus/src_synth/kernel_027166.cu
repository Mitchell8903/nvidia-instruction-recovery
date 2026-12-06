// task: Verify `float` watermarking payload using an asymmetric decryption algorithm and public key.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input data to be watermarked (char*), size: size of data (int), publicKey: public key for decryption (char*), keySize: size of public key (int)
// bounds: size > 0, keySize > 0
// launch: grid stride loop over data

__device__ float decrypt(float cipher, const char* publicKey, int keySize) {
    float result = 0.0f;
    for (int i = 0; i < keySize; ++i) {
        result += (float)(publicKey[i] - '0') * pow(10.0f, keySize - i - 1);
    }
    return result;
}

extern "C" __global__ void kernel_entry(char* data, int size, const char* publicKey, int keySize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float watermarkedData = static_cast<float>(data[idx]);
        float decryptedPayload = decrypt(watermarkedData, publicKey, keySize);
        // Removed __syncthreads() here
        data[idx] = static_cast<char>(decryptedPayload);
    }
}
