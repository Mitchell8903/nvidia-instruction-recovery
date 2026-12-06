// task: Filter events based on reconstructed photon multiplicity (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   photons_per_event: number of photons per event (int)
// bounds: photons_per_event >= 0
// launch: grid stride loop with thread idx as event index

__device__ void filter_events(int* __restrict__ photon_multiplicities, int* __restrict__ event_mask, int max_events) {
    const int event_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (event_idx >= max_events) return;

    int photons_per_event = photon_multiplicities[event_idx];
    if (photons_per_event > 0) {
        // Removed __syncthreads() here
        event_mask[event_idx] = 1;
    } else {
        event_mask[event_idx] = 0;
    }
}

extern "C" __global__ void kernel_entry(int* __restrict__ photon_multiplicities, int* __restrict__ event_mask, int max_events) {
    filter_events(photon_multiplicities, event_mask, max_events);
}
