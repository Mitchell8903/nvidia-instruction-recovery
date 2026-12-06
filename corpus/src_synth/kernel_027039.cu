// task: Select `float` embedding locations based on a secret key and texture hash.
// injection_type: safe

#include <cuda_runtime.h>

// args:   key (secret key), input (input data), output (output data)
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: launch with any grid and block size

__device__ float hash(float key, int idx) {
    return fmodf(sin(key + idx * 123.456f) * 100000.0f, 1.0f);
}

extern "C" __global__ void kernel_entry(
    const char* key,
    const float* input,
    float* output,
    int input_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    float secret_key = static_cast<float>(key[idx % 32]);
    float hash_value = hash(secret_key, static_cast<int>(idx));

    output[idx] = input[static_cast<int>(hash_value * input_size)];
}
