// task: Decode normals from two bytes (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   normals: output array of decoded normals
// bounds: normals points to a valid memory location with enough space for 3 floats per thread
// launch: 1 block, 1 thread

extern "C" __global__ void kernel_entry(float* normals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Introduce out-of-bounds read by shifting the index by +1
    char byte0 = __ldg(reinterpret_cast<const char*>(&normals[idx * 3 + 1]));
    char byte1 = __ldg(reinterpret_cast<const char*>(&normals[idx * 3 + 2]));
    
    // Decode bytes to floats
    float x = static_cast<float>(static_cast<int>(byte0) - 127.5f) / 127.5f;
    float y = static_cast<float>(static_cast<int>(byte1) - 127.5f) / 127.5f;
    
    // Write the decoded normal
    normals[idx * 3] = x;
    normals[idx * 3 + 1] = y;
    normals[idx * 3 + 2] = 0.0f; // Assuming z component is always zero based on input format
}
