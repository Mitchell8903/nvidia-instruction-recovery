// task: Smart meter data processing (kW, kVAr, kVA, float per time interval)
// injection_type: waw_data_race

// args:   kW: input power in kilowatts (float*), n: number of intervals (int)
// bounds: 0 <= i < n
// launch: grid-stride loop over kW

extern "C" __global__ void kernel_entry(float *kW, int n) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(n)) return;

    // Perform operations on kW[global_idx]
    float kVA = kW[global_idx] * 1000; // Convert kW to kVA
    kW[global_idx] = kVA; // Introduce WAW data race by removing atomicity

    __syncthreads();
}
