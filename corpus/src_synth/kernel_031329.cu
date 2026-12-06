// task: Apply well source/sink terms to pressure vector (double, atomic adds per well)
// injection_type: war_data_race

// args:   double *pressure, int *wells, double *sources, double *sinks, int num_wells
// bounds: pressure is long enough to hold all elements, wells contains valid indices into pressure, sources/sinks contain valid values for each well
// launch: grid stride loop over num_wells

extern "C" __global__ void kernel_entry(double *pressure, int *wells, double *sources, double *sinks, int num_wells) {
    int well_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (well_idx >= num_wells) return;

    long long well_offset = wells[well_idx];
    if (well_offset < 0 || well_offset >= long(pressure)) return;

    atomicAdd(&pressure[well_offset], sources[well_idx]);

    __syncthreads();

    atomicAdd(&pressure[well_offset], sinks[well_idx]);
}
