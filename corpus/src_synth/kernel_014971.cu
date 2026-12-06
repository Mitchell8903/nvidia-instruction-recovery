// task: Simulate neutrino interactions in a detector volume (float)
// injection_type: safe

// args:   pos - position of the neutrino interaction (float3)
// bounds: pos is within the detector volume boundaries
// launch: 1 block per thread, grid size irrelevant

#include <cuda_runtime.h>

__device__ float dotProduct(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(float* pos) {
    int idx = threadIdx.x;

    if (idx >= blockDim.x)
        return;

    float3 interactionPos = *(float3*)(pos + idx);
    float energy = 1.0f; // Simplified for demonstration

    // Simulate some interaction logic
    float distanceFromCenter = dotProduct(interactionPos, interactionPos);
    float absorbedEnergy = energy * (distanceFromCenter > 100.0f ? 0.5f : 0.8f);

    // Update the position with absorbed energy
    *(float3*)(pos + idx) = make_float3(interactionPos.x * absorbedEnergy, interactionPos.y * absorbedEnergy, interactionPos.z * absorbedEnergy);
}
