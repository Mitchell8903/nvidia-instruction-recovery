// task: Update agent internal clock (float)
// injection_type: raw_data_race

// args:   float *clock, int dt
// bounds: clock points to a valid memory location; dt is non-negative
// launch: grid-stride loop over clock array

extern "C" __global__ void kernel_entry(float *clock, int dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    clock[idx] += static_cast<float>(dt); // Remove or relocate the synchronization barrier
}
