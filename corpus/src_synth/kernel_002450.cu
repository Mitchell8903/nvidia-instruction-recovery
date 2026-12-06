// task: Perform in-place C2R IFFT for float2 input to float output (packed)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* c2r_input, float* real_output, int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n / 2) {
        int even_index = index << 1;
        int odd_index = even_index + 1;

        // Read complex numbers from global memory
        float2 z_even = c2r_input[even_index];
        float2 z_odd = c2r_input[odd_index];

        // Perform IFFT operation
        float real_part = (z_even.x * z_even.x - z_odd.x * z_odd.x) + 0.5f;
        float imag_part = (z_even.y * z_even.y - z_odd.y * z_odd.y) + 0.5f;

        // Write result to global memory
        real_output[index] = real_part; // Non-atomic write introduced here
    }
}
