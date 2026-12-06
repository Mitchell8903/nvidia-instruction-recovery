// task: Select events with multiple high-energy jets (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* events, // [in] array of event data
    int num_events,      // [in] number of events
    float min_energy,    // [in] minimum jet energy threshold
    float max_energy,    // [in] maximum jet energy threshold
    int* output,         // [out] buffer for selected events
    int* output_count    // [out] count of selected events
) {
    __shared__ float shared_jets[256];

    int event_id = blockIdx.x * blockDim.x + threadIdx.x;
    int jet_offset = event_id * 4; // Assuming each event has 4 jets

    if (event_id < num_events) {
        bool selected = false;

        for (int i = 0; i < 4 && !selected; ++i) { // grid-stride loop
            int jet_idx = jet_offset + i;
            float jet_energy = events[jet_idx];

            if (jet_energy >= min_energy && jet_energy <= max_energy) {
                selected = true;
                shared_jets[threadIdx.x] = jet_energy;
            }
        }

        __syncthreads();

        int count = 0;

        for (int i = 0; i < blockDim.x; ++i) { // grid-stride loop
            if (shared_jets[i] > 0.0f) {
                output[blockIdx.x * blockDim.x + count] = event_id;
                count++;
            }
        }

        atomicAdd(output_count, count);
    }
}
