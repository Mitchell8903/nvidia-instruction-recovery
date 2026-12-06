// task: Neural spiking activity simulation (float, integrate-and-fire)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   spike_threshold: float - threshold for spiking
// bounds: grid.x * blockDim.x <= num_neurons
// launch: 1D grid with at least as many blocks as neurons
extern "C" __global__ void kernel_entry(float* potentials, float* spikes, float spike_threshold, int num_neurons) {
    long long neuron_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (neuron_id >= num_neurons) return;

    __shared__ float shared_potential[256];
    shared_potential[threadIdx.x] = potentials[neuron_id];
    // Removed the first __syncthreads()

    float potential = shared_potential[threadIdx.x];
    bool spiked = potential >= spike_threshold;
    if (spiked) {
        spikes[neuron_id] = 1.0f;
    } else {
        spikes[neuron_id] = 0.0f;
    }

    __syncthreads();
}
