// task: Adjust brightness for int8_t image (C[i]=A[i]+B)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[input image], B[brightness adjustment], C[output image]
// bounds: A and C have the same dimensions; B is a single value
// launch: grid-stride loop over all pixels

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int8_t* C, size_t width, size_t height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Ensure bounds
    idx = idx % (width * height);

    // Adjust brightness and clamp result within int8_t range
    int32_t adjustedValue = static_cast<int32_t>(A[idx]) + B[0]; // OOB READ HERE
    adjustedValue = max(adjustedValue, static_cast<int32_t>(SCHAR_MIN));
    adjustedValue = min(adjustedValue, static_cast<int32_t>(SCHAR_MAX));

    C[idx] = static_cast<int8_t>(adjustedValue);
}
