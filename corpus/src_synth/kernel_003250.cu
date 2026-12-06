// task: Update ray payloads after a bounce event (float4, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_payloads: pointer to ray payloads, float4 type
// bounds: p_payloads is valid for [0, N-1], where N is the total number of rays
// launch: 1D grid with block size equal to the number of rays (N)

extern "C" __global__ void kernel_entry(float4* p_payloads) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= blockDim.x) return;

    // Example payload update logic
    float4& payload = p_payloads[index];
    payload.x += 1.0f;  // Simple modification to the payload

    // Introducing OOB write vulnerability
    p_payloads[index + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);  // Write one past the allocated range
}
