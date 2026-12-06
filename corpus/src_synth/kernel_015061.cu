// task: Reconstruct Higgs boson decays to b-quark pairs (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   px1: momentum x of first quark, py1: momentum y of first quark, pz1: momentum z of first quark, e1: energy of first quark
// bounds: px1, py1, pz1, e1 must be valid floats
// launch: grid-stride loop over particles, block size can vary

__device__ float4 reconstruct_b_quark_pair(float px1, float py1, float pz1, float e1) {
    // Example reconstruction logic: calculate invariant mass of the b-quark pair
    float4 result;
    result.x = px1; // px2 is assumed to be the negative of px1 for simplicity
    result.y = py1; // py2 is assumed to be the negative of py1 for simplicity
    result.z = pz1 + (-pz1); // pz2 is assumed to be the negative of pz1 for simplicity
    result.w = e1 + (-e1); // E2 is assumed to be the negative of e1 for simplicity

    return result;
}

extern "C" __global__ void kernel_entry(float* px, float* py, float* pz, float* e, float* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x / 2) {
        return; // Only process the first half of particles
    }

    float px1 = px[idx];
    float py1 = py[idx];
    float pz1 = pz[idx];
    float e1 = e[idx];

    float4 result = reconstruct_b_quark_pair(px1, py1, pz1, e1);

    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent thread
    }

    results[idx] = result.w; // Store the invariant mass
}
