// task: In-place extraction of `half` watermark from DWT coefficients using a QIM decoder.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* dwt_coeffs, int num_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_coeffs) return;

    // Extract the QIM watermark from DWT coefficients
    // Assuming the QIM watermark is embedded in the least significant bit of every coefficient
    char qim_watermark = dwt_coeffs[idx] & 1; // Extract LSB

    // Store the extracted QIM watermark back to memory (in-place)
    dwt_coeffs[idx] = threadIdx.x % 2; // Non-atomic write, WAW race
}
