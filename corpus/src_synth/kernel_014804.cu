// task: Generate uniform float numbers (Threefry4x32-20) for generating random sparse matrix values.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptr_out: output array of float values, n: number of elements to generate
// bounds: 0 <= n <= gridDim.x * blockDim.x * sizeof(float)
// launch: 1D block with grid size large enough to cover all elements

extern "C" __global__ void kernel_entry(float* ptr_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Threefry4x32-20 state initialization
    unsigned int s[4] = {static_cast<unsigned int>(idx), 0x9e3779b9, 0x9e3779b9, idx};
    for (int i = 0; i < 16; ++i) {
        unsigned int a = s[0];
        unsigned int b = s[1] + i;
        a += b;
        s[1] = ((a << 5) | (a >> 27)) ^ b;
        s[0] = ((s[3] << 5) | (s[3] >> 27)) ^ (a ^ (b << 9));
        s[3] = ((s[2] << 5) | (s[2] >> 27)) ^ (a ^ (b << 18));
    }

    // Output the random value
    ptr_out[idx] = static_cast<float>(s[0]);
}
