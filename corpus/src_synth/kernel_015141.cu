// task: Reconstruct K-short mesons from two-pion decays (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pion1: Pointer to array of first pion momenta (float4)
//         pion2: Pointer to array of second pion momenta (float4)
//         mesons: Pointer to output array of reconstructed K-short meson four-momenta (float4)
// bounds: pion1 and pion2 arrays have at least 2 * N entries, where N is the number of events
// launch: Each thread processes one event

extern "C" __global__ void kernel_entry(const float4* pion1, const float4* pion2, float4* mesons) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 2 * gridDim.x * blockDim.x / 2) return; // Ensure we only process N events
    
    // Bounds check for pion arrays
    if (2 * idx >= 2 * gridDim.x * blockDim.x || 2 * idx + 1 >= 2 * gridDim.x * blockDim.x) return;
    
    float4 p1 = pion1[idx]; // Out-of-bounds read here, shift index by -1
    float4 p2 = pion2[idx];
    
    // Bounds check for mesons array
    if (idx >= gridDim.x * blockDim.x / 2) return;
    
    // Construct K-short meson four-momentum
    float4 meson = make_float4(p1.x + p2.x, p1.y + p2.y, p1.z + p2.z, p1.w + p2.w);
    
    // Store the result
    mesons[idx] = meson;
}
