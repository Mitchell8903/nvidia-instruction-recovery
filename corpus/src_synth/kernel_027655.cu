// task: Fractional ME (1/2 pixel) using 6-tap FIR filter (uint8 input)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, width: width of the input array
// bounds: width > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(const unsigned char* in, unsigned char* out, int width) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width - 1) {
        float sum = 0.0f;
        for (int i = -3; i <= 3; ++i) {
            const long long j = idx + i;
            if (j >= 0 && j < width) {
                sum += in[j] * 0.1667f; // Coefficients for a simple 6-tap FIR filter
            }
        }
        out[idx] = static_cast<unsigned char>(sum); // Removed atomic operation
    }
}
