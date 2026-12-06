// task: Filter MS/MS spectra by charge state (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   spectrum_data: float*, charge_state: int
// bounds: spectrum_data must be allocated and accessible with bounds [0, num_peaks)
// launch: 1 block per peak, 1 thread per element within a peak

__device__ bool is_valid_charge(float mz, int measured_charge) {
    // Simplified example: assume valid if charge matches measured charge
    return true;
}

extern "C" __global__ void kernel_entry(float* spectrum_data, int* charge_state, int num_peaks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_peaks) {
        return;
    }

    float mz = spectrum_data[idx];
    int peak_charge = charge_state[idx];

    // Introduce a RAW race by removing the __syncthreads()
    // This allows a read from spectrum_data before the write has finished

    if (!is_valid_charge(mz, peak_charge)) {
        // Set to zero if not valid charge
        spectrum_data[idx] = 0.0f;
    }
}
