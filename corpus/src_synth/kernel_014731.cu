// task: Generate uniform float numbers (PCG32) to fill a 1D array of float4 values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output: pointer to float4 array, count: number of elements to generate
// bounds: output is valid for 0 <= idx < count; count > 0
// launch: grid-stride loop over count with block size 256

extern "C" __global__ void kernel_entry(float4* output, int count) {
    const long long id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;

    unsigned int state = 1; // Initial state
    for (int i = 0; i < id; ++i) {
        state = (state * 6364136223859797393ULL + 1442695040888963407ULL);
    }
    float4 value;
    value.x = fminf(fmaxf((state >> 18) * (1.0f / 4294967296.0f), -1.0f), 1.0f);
    state = (state * 6364136223859797393ULL + 1442695040888963407ULL);
    value.y = fminf(fmaxf((state >> 18) * (1.0f / 4294967296.0f), -1.0f), 1.0f);
    state = (state * 6364136223859797393ULL + 1442695040888963407ULL);
    value.z = fminf(fmaxf((state >> 18) * (1.0f / 4294967296.0f), -1.0f), 1.0f);
    state = (state * 6364136223859797393ULL + 1442695040888963407ULL);
    value.w = fminf(fmaxf((state >> 18) * (1.0f / 4294967296.0f), -1.0f), 1.0f);

    output[id] = value; // Injected WAW race: non-atomic write
}
