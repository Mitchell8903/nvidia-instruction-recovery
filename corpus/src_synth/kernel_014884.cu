// task: Apply a cut on pseudorapidity for jets (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* jets_pseudorapidity, int* jet_ids, float* output, int num_jets, float pseudorapidity_cut) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_jets) return;

    float pseudorapidity = jets_pseudorapidity[tid];
    int jet_id = jet_ids[tid];

    // Race condition introduced by removing __syncthreads()
    output[jet_id] = 0.0f; // Write phase
    __syncthreads();      // Missing synchronization barrier

    if (fabs(pseudorapidity) < pseudorapidity_cut) {
        output[jet_id] = 1.0f;
    }
}
